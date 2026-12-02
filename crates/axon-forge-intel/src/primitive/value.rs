//! The typed values a ForgePrimitive takes and returns.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::error::{ForgeError, Result};

/// A typed input or output value: exact integers, text, booleans, lists and
/// records. There is no float and nothing executable; a rational or decimal
/// quantity travels as text in its declared form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedValue {
    /// The absent value of an optional record field.
    Null,
    /// A boolean.
    Boolean(bool),
    /// An exact integer.
    Integer(i64),
    /// Text.
    Text(String),
    /// An ordered list.
    List(Vec<TypedValue>),
    /// A record with named fields.
    Record(BTreeMap<String, TypedValue>),
}

impl TypedValue {
    /// A text value.
    pub fn text(s: impl Into<String>) -> TypedValue {
        TypedValue::Text(s.into())
    }

    /// A record from its fields.
    pub fn record<K: Into<String>>(
        fields: impl IntoIterator<Item = (K, TypedValue)>,
    ) -> TypedValue {
        TypedValue::Record(fields.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }

    /// The text, if this is text.
    pub fn as_text(&self) -> Option<&str> {
        match self {
            TypedValue::Text(s) => Some(s),
            _ => None,
        }
    }

    /// The integer, if this is an integer.
    pub fn as_integer(&self) -> Option<i64> {
        match self {
            TypedValue::Integer(n) => Some(*n),
            _ => None,
        }
    }

    /// The fields, if this is a record.
    pub fn as_record(&self) -> Option<&BTreeMap<String, TypedValue>> {
        match self {
            TypedValue::Record(fields) => Some(fields),
            _ => None,
        }
    }

    /// The fields of a record that has exactly the keys in `keys`.
    pub(crate) fn closed_record<const N: usize>(
        &self,
        keys: [&str; N],
    ) -> Option<[&TypedValue; N]> {
        let fields = self.as_record()?;
        if fields.len() != N {
            return None;
        }
        let mut out = [&TypedValue::Null; N];
        for (slot, key) in out.iter_mut().zip(keys) {
            *slot = fields.get(key)?;
        }
        Some(out)
    }

    /// Read a value from JSON. Refuses a number that is not an integer in
    /// the `i64` range.
    pub fn from_json(value: &Value) -> Result<TypedValue> {
        Ok(match value {
            Value::Null => TypedValue::Null,
            Value::Bool(b) => TypedValue::Boolean(*b),
            Value::Number(n) => TypedValue::Integer(n.as_i64().ok_or_else(|| {
                ForgeError::refused(
                    "primitive.value",
                    "input",
                    format!("{n} is not an exact integer in the signed 64-bit range"),
                )
            })?),
            Value::String(s) => TypedValue::Text(s.clone()),
            Value::Array(items) => TypedValue::List(
                items
                    .iter()
                    .map(TypedValue::from_json)
                    .collect::<Result<_>>()?,
            ),
            Value::Object(map) => TypedValue::Record(
                map.iter()
                    .map(|(k, v)| Ok((k.clone(), TypedValue::from_json(v)?)))
                    .collect::<Result<_>>()?,
            ),
        })
    }

    /// The value as JSON.
    pub fn to_json(&self) -> Value {
        match self {
            TypedValue::Null => Value::Null,
            TypedValue::Boolean(b) => Value::Bool(*b),
            TypedValue::Integer(n) => Value::from(*n),
            TypedValue::Text(s) => Value::String(s.clone()),
            TypedValue::List(items) => {
                Value::Array(items.iter().map(TypedValue::to_json).collect())
            }
            TypedValue::Record(fields) => Value::Object(
                fields
                    .iter()
                    .map(|(k, v)| (k.clone(), v.to_json()))
                    .collect(),
            ),
        }
    }
}
