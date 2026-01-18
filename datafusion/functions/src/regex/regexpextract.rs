use std::any::Any;
use std::borrow::Cow;
use std::sync::Arc;

use arrow::array::{Array, ArrayAccessor, ArrayIter, ArrayRef, AsArray, OffsetSizeTrait};
use arrow::array::{GenericStringArray, StringViewArray};
use arrow::datatypes::{DataType, Int64Type};
use datafusion_common::cast::{
    as_large_string_array, as_string_array, as_string_view_array,
};
use datafusion_common::hash_map::Entry;
use datafusion_common::{
    DataFusionError, HashMap, Result, ScalarValue, exec_err, internal_err, plan_err,
};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarUDFImpl, Signature, TypeSignature, Volatility,
};
use datafusion_macros::user_doc;
use itertools::Either;
use regex::Regex;

#[user_doc(
    doc_section(label = "Regular Expression Functions"),
    description = "Extracts a substring that matches a [regular expression](https://docs.rs/regex/latest/regex/#syntax) and returns the specified capture group (Spark-compatible semantics; see Spark's `regexp_extract`: https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.functions.regexp_extract.html).",
    syntax_example = "regexp_extract(str, regexp, idx[, flags])",
    sql_example = r#"```sql
> select regexp_extract('100-200', '(\\d+)-(\\d+)', 1);
+--------------------------------------------------------------------------+
| regexp_extract(Utf8("100-200"),Utf8("(\\d+)-(\\d+)"),Int64(1)) |
+--------------------------------------------------------------------------+
| 100                                                                      |
+--------------------------------------------------------------------------+
> select regexp_extract('100-200', '(\\d+)-(\\d+)', 0);
+--------------------------------------------------------------------------+
| regexp_extract(Utf8("100-200"),Utf8("(\\d+)-(\\d+)"),Int64(0)) |
+--------------------------------------------------------------------------+
| 100-200                                                                  |
+--------------------------------------------------------------------------+
> select regexp_extract('aBc', '(b|d)', 1, 'i');
+-------------------------------------------------------------------+
| regexp_extract(Utf8("aBc"),Utf8("(b|d)"),Int64(1),Utf8("i")) |
+-------------------------------------------------------------------+
| B                                                                 |
+-------------------------------------------------------------------+
> select regexp_extract('no match', '(\\d+)', 0);
+--------------------------------------------------------------------+
| regexp_extract(Utf8("no match"),Utf8("(\\d+)"),Int64(0)) |
+--------------------------------------------------------------------+
|                                                                    |
+--------------------------------------------------------------------+
```"#,
    standard_argument(name = "str", prefix = "String"),
    standard_argument(name = "regexp", prefix = "Regular"),
    argument(
        name = "idx",
        description = "Capture group index to return. Use 0 to return the entire match. If there is no match (or the requested group does not exist), returns an empty string."
    ),
    argument(
        name = "flags",
        description = r#"Optional regular expression flags that control the behavior of the regular expression. This parameter is a DataFusion extension (Spark's `regexp_extract` does not take flags).

The following flags are supported:
  - **i**: case-insensitive: letters match both upper and lower case
  - **m**: multi-line mode: ^ and $ match begin/end of line
  - **s**: allow . to match \n
  - **R**: enables CRLF mode: when multi-line mode is enabled, \r\n is used
  - **U**: swap the meaning of x* and x*?"#
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RegexpExtractFunc {
    signature: Signature,
}
impl Default for RegexpExtractFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexpExtractFunc {
    pub fn new() -> Self {
        use DataType::*;
        use TypeSignature::*;
        Self {
            signature: Signature::one_of(
                vec![
                    Exact(vec![Utf8View, Utf8View, Int64]),
                    Exact(vec![Utf8View, Utf8View, Int64, Utf8View]),
                    Exact(vec![LargeUtf8, LargeUtf8, Int64]),
                    Exact(vec![LargeUtf8, LargeUtf8, Int64, LargeUtf8]),
                    Exact(vec![Utf8, Utf8, Int64]),
                    Exact(vec![Utf8, Utf8, Int64, Utf8]),
                ],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for RegexpExtractFunc {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        "regexp_extract"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        use DataType::*;
        Ok(match &arg_types[0] {
            Utf8View | BinaryView => Utf8View,
            Utf8 | Binary => Utf8,
            LargeUtf8 | LargeBinary => LargeUtf8,
            Null => Null,
            Dictionary(_, t) => match **t {
                Utf8 | Binary => Utf8,
                LargeUtf8 | LargeBinary => LargeUtf8,
                Null => Null,
                _ => {
                    return plan_err!(
                        "the regexp_extract can only accept strings but got {:?}",
                        **t
                    );
                }
            },
            other => {
                return plan_err!(
                    "The regexp_extract function can only accept strings. Got {other}"
                );
            }
        })
    }

    fn invoke_with_args(
        &self,
        args: datafusion_expr::ScalarFunctionArgs,
    ) -> Result<ColumnarValue> {
        let args = &args.args;

        let len = args
            .iter()
            .fold(Option::<usize>::None, |acc, arg| match arg {
                ColumnarValue::Scalar(_) => acc,
                ColumnarValue::Array(a) => Some(a.len()),
            });

        let is_scalar = len.is_none();
        let result = regexp_extract_func(args, len);
        if is_scalar {
            // If all inputs are scalar, keeps output as scalar
            let result = result.and_then(|arr| ScalarValue::try_from_array(&arr, 0));
            result.map(ColumnarValue::Scalar)
        } else {
            result.map(ColumnarValue::Array)
        }
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

fn regexp_extract_func(args: &[ColumnarValue], len: Option<usize>) -> Result<ArrayRef> {
    if !(args.len() == 3 || args.len() == 4) {
        return exec_err!(
            "regexp_extract was called with {} arguments. It requires 3 or 4.",
            args.len()
        );
    }

    let inferred_length = len.unwrap_or(1);

    let arrays = args
        .iter()
        .map(|arg| arg.to_array(inferred_length))
        .collect::<Result<Vec<_>>>()?;

    let group_indexes = arrays[2].as_primitive::<Int64Type>();

    match arrays[0].data_type() {
        DataType::Utf8 => {
            let values = as_string_array(&arrays[0])?;
            let patterns = as_string_array(&arrays[1])?;
            let flags = arrays
                .get(3)
                .map(|a| as_string_array(a.as_ref()))
                .transpose()?;
            regexp_extract::<i32, _>(values, patterns, group_indexes, flags)
        }
        DataType::LargeUtf8 => {
            let values = as_large_string_array(&arrays[0])?;
            let patterns = as_large_string_array(&arrays[1])?;
            let flags = arrays
                .get(3)
                .map(|a| as_large_string_array(a.as_ref()))
                .transpose()?;
            regexp_extract::<i64, _>(values, patterns, group_indexes, flags)
        }
        DataType::Utf8View => {
            let values = as_string_view_array(&arrays[0])?;
            let patterns = as_string_view_array(&arrays[1])?;
            let flags = arrays
                .get(3)
                .map(|a| as_string_view_array(a.as_ref()))
                .transpose()?;
            regexp_extract::<i32, _>(values, patterns, group_indexes, flags)
        }
        other => {
            internal_err!("Unsupported data type {other:?} for function regexp_extract")
        }
    }
}

fn compile_regex_for_extract(pattern: &str, flags: Option<&str>) -> Result<Regex> {
    if flags.is_some_and(|f| f.contains('g')) {
        return plan_err!("regexp_extract() does not support the \"global\" flag");
    }

    let compiled_pattern = match flags {
        None | Some("") => pattern.to_string(),
        Some(flags) => format!("(?{flags}){pattern}"),
    };

    Regex::new(&compiled_pattern).map_err(|err| DataFusionError::External(Box::new(err)))
}

pub fn regexp_extract<'a, T: OffsetSizeTrait, U>(
    values: U,
    patterns: U,
    group_indexes: &arrow::array::PrimitiveArray<Int64Type>,
    flags: Option<U>,
) -> Result<ArrayRef>
where
    U: ArrayAccessor<Item = &'a str>,
{
    // TODO: use a limited size LRU cache instead of unbounded cache
    let mut cache = HashMap::new();

    let datatype = values.data_type().to_owned();

    let values_iter = ArrayIter::new(values);
    let patterns_iter = ArrayIter::new(patterns);
    let group_iter = group_indexes.iter();
    let flags_iter = match flags {
        Some(f) => Either::Left(ArrayIter::new(f).map(Some)),
        None => Either::Right(std::iter::repeat(Some(Option::<&str>::None))),
    };

    let result_iter = values_iter
        .zip(patterns_iter)
        .zip(group_iter)
        .zip(flags_iter)
        .map(|(((value, pattern), group_index), flags)| {
            match (value, pattern, group_index, flags) {
                (Some(value), Some(pattern), Some(group_index), Some(flags)) => {
                    if group_index < 0 {
                        return plan_err!(
                            "regexp_extract group index must be non-negative, got {group_index}"
                        );
                    }

                    let key = if let Some(flags) = flags && !flags.is_empty() {
                        Cow::Owned(format!("{pattern}\u{0}{flags}"))
                    } else {
                        Cow::Borrowed(pattern)
                    };

                    let re = match cache.entry(key) {
                        Entry::Vacant(vacant_entry) => {
                            compile_regex_for_extract(pattern, flags).map(|re| {
                                vacant_entry.insert(re)
                            })
                        }
                        Entry::Occupied(occupied_entry) => Ok(occupied_entry.into_mut()),
                    };

                    re.map(|re| {
                        re.captures(value)
                            .and_then(|caps| caps.get(group_index as usize))
                            .map(|m| m.as_str())
                            .unwrap_or("")
                    })
                    .map(Some)
                }
                _ => Ok(None),
            }
        });

    match datatype {
        DataType::Utf8 | DataType::LargeUtf8 => {
            let result = result_iter.collect::<Result<GenericStringArray<T>>>()?;
            Ok(Arc::new(result) as ArrayRef)
        }
        DataType::Utf8View => {
            let result = result_iter.collect::<Result<StringViewArray>>()?;
            Ok(Arc::new(result) as ArrayRef)
        }
        other => exec_err!("Unsupported data type {other:?} for function regexp_extract"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow::array::{Int64Array, LargeStringArray, StringArray, StringViewArray};
    use arrow::datatypes::Field;
    use datafusion_common::config::ConfigOptions;
    use datafusion_expr::ScalarFunctionArgs;

    fn for_each_string_type(mut f: impl FnMut(DataType)) {
        f(DataType::Utf8);
        f(DataType::LargeUtf8);
        f(DataType::Utf8View);
    }

    fn make_string_scalar(dt: &DataType, value: Option<&str>) -> ScalarValue {
        let value = value.map(|v| v.to_string());
        match dt {
            DataType::Utf8 => ScalarValue::Utf8(value),
            DataType::LargeUtf8 => ScalarValue::LargeUtf8(value),
            DataType::Utf8View => ScalarValue::Utf8View(value),
            other => panic!("unsupported string type in test helper: {other:?}"),
        }
    }

    fn make_string_array(dt: &DataType, values: Vec<Option<&str>>) -> ArrayRef {
        match dt {
            DataType::Utf8 => Arc::new(StringArray::from(values)) as ArrayRef,
            DataType::LargeUtf8 => Arc::new(LargeStringArray::from(values)) as ArrayRef,
            DataType::Utf8View => Arc::new(StringViewArray::from(values)) as ArrayRef,
            other => panic!("unsupported string type in test helper: {other:?}"),
        }
    }

    fn assert_string_scalar_result(
        dt: &DataType,
        result: ColumnarValue,
        expected: Option<&str>,
    ) {
        match (dt, result) {
            (DataType::Utf8, ColumnarValue::Scalar(ScalarValue::Utf8(v))) => {
                assert_eq!(v.as_deref(), expected)
            }
            (DataType::LargeUtf8, ColumnarValue::Scalar(ScalarValue::LargeUtf8(v))) => {
                assert_eq!(v.as_deref(), expected)
            }
            (DataType::Utf8View, ColumnarValue::Scalar(ScalarValue::Utf8View(v))) => {
                assert_eq!(v.as_deref(), expected)
            }
            (other_dt, other) => panic!(
                "unexpected result for {other_dt:?}: {other:?} (expected a scalar of same string type)",
            ),
        }
    }

    fn assert_string_array_result(
        dt: &DataType,
        result: ColumnarValue,
        expected: Vec<Option<&str>>,
    ) {
        let ColumnarValue::Array(arr) = result else {
            panic!("expected array result");
        };

        match dt {
            DataType::Utf8 => {
                let expected = StringArray::from(expected);
                assert_eq!(arr.as_ref(), &expected);
            }
            DataType::LargeUtf8 => {
                let expected = LargeStringArray::from(expected);
                assert_eq!(arr.as_ref(), &expected);
            }
            DataType::Utf8View => {
                let expected = StringViewArray::from(expected);
                assert_eq!(arr.as_ref(), &expected);
            }
            other => panic!("unsupported string type in test helper: {other:?}"),
        }
    }

    fn invoke_regexp_extract(args: Vec<ColumnarValue>) -> Result<ColumnarValue> {
        let inferred_length = args
            .iter()
            .fold(Option::<usize>::None, |acc, arg| match arg {
                ColumnarValue::Scalar(_) => acc,
                ColumnarValue::Array(a) => Some(a.len()),
            })
            .unwrap_or(1);

        let arg_fields: Vec<arrow::datatypes::FieldRef> = args
            .iter()
            .enumerate()
            .map(|(idx, a)| {
                let dt = match a {
                    ColumnarValue::Scalar(s) => s.data_type(),
                    ColumnarValue::Array(a) => a.data_type().clone(),
                };
                Field::new(format!("arg_{idx}"), dt, true).into()
            })
            .collect();

        let arg_types = arg_fields
            .iter()
            .map(|f| f.data_type().clone())
            .collect::<Vec<_>>();
        let return_type = RegexpExtractFunc::new().return_type(&arg_types)?;
        let return_field = Field::new("f", return_type, true).into();

        RegexpExtractFunc::new().invoke_with_args(ScalarFunctionArgs {
            args,
            arg_fields,
            number_rows: inferred_length,
            return_field,
            config_options: Arc::new(ConfigOptions::default()),
        })
    }

    #[test]
    fn test_regexp_extract_scalar_across_string_types() {
        let value = "100-200";
        let pattern = r"(\d+)-(\d+)";

        for_each_string_type(|dt| {
            // idx=1 => first capture group
            let res = invoke_regexp_extract(vec![
                ColumnarValue::Scalar(make_string_scalar(&dt, Some(value))),
                ColumnarValue::Scalar(make_string_scalar(&dt, Some(pattern))),
                ColumnarValue::Scalar(ScalarValue::Int64(Some(1))),
            ])
            .unwrap();
            assert_string_scalar_result(&dt, res, Some("100"));

            // idx=0 => full match
            let res = invoke_regexp_extract(vec![
                ColumnarValue::Scalar(make_string_scalar(&dt, Some(value))),
                ColumnarValue::Scalar(make_string_scalar(&dt, Some(pattern))),
                ColumnarValue::Scalar(ScalarValue::Int64(Some(0))),
            ])
            .unwrap();
            assert_string_scalar_result(&dt, res, Some("100-200"));

            // idx=2 => second capture group
            let res = invoke_regexp_extract(vec![
                ColumnarValue::Scalar(make_string_scalar(&dt, Some(value))),
                ColumnarValue::Scalar(make_string_scalar(&dt, Some(pattern))),
                ColumnarValue::Scalar(ScalarValue::Int64(Some(2))),
            ])
            .unwrap();
            assert_string_scalar_result(&dt, res, Some("200"));

            // No match => empty string
            let res = invoke_regexp_extract(vec![
                ColumnarValue::Scalar(make_string_scalar(&dt, Some("no match"))),
                ColumnarValue::Scalar(make_string_scalar(&dt, Some(r"(\d+)"))),
                ColumnarValue::Scalar(ScalarValue::Int64(Some(0))),
            ])
            .unwrap();
            assert_string_scalar_result(&dt, res, Some(""));
        });
    }

    #[test]
    fn test_regexp_extract_named_capture_group_across_string_types() {
        // Spark uses Java regular expressions, which support named capture groups
        // (e.g. (?<name>...)). `regexp_extract` still selects by numeric index.
        for_each_string_type(|dt| {
            let res = invoke_regexp_extract(vec![
                ColumnarValue::Scalar(make_string_scalar(&dt, Some("abc-123"))),
                ColumnarValue::Scalar(make_string_scalar(
                    &dt,
                    Some(r"(?<word>abc)-(?<num>\d+)"),
                )),
                ColumnarValue::Scalar(ScalarValue::Int64(Some(2))),
            ])
            .unwrap();

            assert_string_scalar_result(&dt, res, Some("123"));
        });
    }

    #[test]
    fn test_regexp_extract_array_with_scalar_pattern_and_flags_across_string_types() {
        for_each_string_type(|dt| {
            let res = invoke_regexp_extract(vec![
                ColumnarValue::Array(make_string_array(
                    &dt,
                    vec![Some("aBc"), Some("xyz"), Some("AbC")],
                )),
                ColumnarValue::Scalar(make_string_scalar(&dt, Some("(b|d)"))),
                ColumnarValue::Scalar(ScalarValue::Int64(Some(1))),
                ColumnarValue::Scalar(make_string_scalar(&dt, Some("i"))),
            ])
            .unwrap();

            assert_string_array_result(&dt, res, vec![Some("B"), Some(""), Some("b")]);
        });
    }

    #[test]
    fn test_regexp_extract_array_null_propagation() {
        for_each_string_type(|dt| {
            let values =
                make_string_array(&dt, vec![Some("100-200"), None, Some("no match")]);
            let patterns =
                make_string_array(&dt, vec![Some(r"(\d+)-(\d+)"), Some(r"(\d+)"), None]);
            let group_indexes =
                Arc::new(Int64Array::from(vec![Some(1), Some(0), Some(0)]));

            let res = invoke_regexp_extract(vec![
                ColumnarValue::Array(values),
                ColumnarValue::Array(patterns),
                ColumnarValue::Array(group_indexes),
            ])
            .unwrap();

            let ColumnarValue::Array(arr) = res else {
                panic!("expected array result");
            };

            assert_string_array_result(
                &dt,
                ColumnarValue::Array(Arc::clone(&arr)),
                vec![Some("100"), None, None],
            );
            assert_eq!(arr.null_count(), 2);
        });
    }

    #[test]
    fn test_regexp_extract_array_null_idx_propagation() {
        for_each_string_type(|dt| {
            let values = make_string_array(
                &dt,
                vec![Some("100-200"), Some("100-200"), Some("no match")],
            );
            let patterns = make_string_array(
                &dt,
                vec![Some(r"(\d+)-(\d+)"), Some(r"(\d+)-(\d+)"), Some(r"(\d+)")],
            );
            let group_indexes = Arc::new(Int64Array::from(vec![Some(1), None, Some(0)]));

            let res = invoke_regexp_extract(vec![
                ColumnarValue::Array(values),
                ColumnarValue::Array(patterns),
                ColumnarValue::Array(group_indexes),
            ])
            .unwrap();

            let ColumnarValue::Array(arr) = res else {
                panic!("expected array result");
            };

            assert_string_array_result(
                &dt,
                ColumnarValue::Array(Arc::clone(&arr)),
                vec![Some("100"), None, Some("")],
            );
            assert_eq!(arr.null_count(), 1);
        });
    }

    #[test]
    fn test_regexp_extract_group_out_of_range_returns_empty() {
        for_each_string_type(|dt| {
            let res = invoke_regexp_extract(vec![
                ColumnarValue::Scalar(make_string_scalar(&dt, Some("100-200"))),
                ColumnarValue::Scalar(make_string_scalar(&dt, Some(r"(\d+)-(\d+)"))),
                ColumnarValue::Scalar(ScalarValue::Int64(Some(3))),
            ])
            .unwrap();

            assert_string_scalar_result(&dt, res, Some(""));
        });
    }

    #[test]
    fn test_regexp_extract_negative_group_is_error() {
        for_each_string_type(|dt| {
            let err = invoke_regexp_extract(vec![
                ColumnarValue::Scalar(make_string_scalar(&dt, Some("100-200"))),
                ColumnarValue::Scalar(make_string_scalar(&dt, Some(r"(\d+)-(\d+)"))),
                ColumnarValue::Scalar(ScalarValue::Int64(Some(-1))),
            ])
            .unwrap_err();

            assert!(
                err.to_string().contains("must be non-negative"),
                "unexpected error: {err}"
            );
        });
    }

    #[test]
    fn test_regexp_extract_rejects_global_flag() {
        for_each_string_type(|dt| {
            let err = invoke_regexp_extract(vec![
                ColumnarValue::Scalar(make_string_scalar(&dt, Some("abc"))),
                ColumnarValue::Scalar(make_string_scalar(&dt, Some(r"(a)"))),
                ColumnarValue::Scalar(ScalarValue::Int64(Some(0))),
                ColumnarValue::Scalar(make_string_scalar(&dt, Some("g"))),
            ])
            .unwrap_err();

            assert!(
                err.to_string().contains("does not support")
                    && err.to_string().contains("global"),
                "unexpected error: {err}"
            );
        });
    }

    #[test]
    fn test_regexp_extract_array_with_flags_across_string_types() {
        for_each_string_type(|dt| {
            let values =
                make_string_array(&dt, vec![Some("aBc"), Some("xyz"), Some("AbC")]);
            let patterns =
                make_string_array(&dt, vec![Some("(b|d)"), Some("(b|d)"), Some("(b|d)")]);
            let flags = make_string_array(&dt, vec![Some("i"), Some("i"), Some("i")]);
            let group_indexes =
                Arc::new(Int64Array::from(vec![Some(1), Some(1), Some(1)]));

            let res = invoke_regexp_extract(vec![
                ColumnarValue::Array(values),
                ColumnarValue::Array(patterns),
                ColumnarValue::Array(group_indexes),
                ColumnarValue::Array(flags),
            ])
            .unwrap();

            assert_string_array_result(&dt, res, vec![Some("B"), Some(""), Some("b")]);
        });
    }
}
