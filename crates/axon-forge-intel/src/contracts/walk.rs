//! The schema-layer toolkit: a shape walk over a strict-parsed JSON value.
//!
//! The walk runs before any typed value exists, so the shapes that derived
//! deserialisation lets through are refused here: a positional array for an
//! object, `null` for an enumeration, a sibling key beside a closed `oneOf`
//! branch. Every object is read through [`Obj`], which records each key the
//! reader asks for; [`Obj::finish`] then refuses any key nobody asked for,
//! which is `additionalProperties: false`.
//!
//! The keyword set is exactly what `PKG/schemas` uses: `type`, closed and open
//! objects, `required`, `enum`, `const`, four `pattern`s, `minLength`,
//! `minimum`, `minItems`, `uniqueItems`, `contains`, two-branch `oneOf` and
//! `if`/`then` (the last two are written out by each contract).

use serde_json::{Map, Value};

use crate::error::{ForgeError, Result};

/// An enumeration of wire strings.
pub trait StrEnum: Sized + Copy + 'static {
    /// The wire values, for error messages.
    const WIRE: &'static [&'static str];
    /// The variant for a wire string.
    fn from_wire(s: &str) -> Option<Self>;
}

/// `^[a-z][a-z0-9_.-]{0,127}$`
pub fn is_artifact_id(s: &str) -> bool {
    let b = s.as_bytes();
    (1..=128).contains(&b.len())
        && b[0].is_ascii_lowercase()
        && b[1..].iter().all(|c| {
            c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'_' | b'.' | b'-')
        })
}

/// `^sha256:[0-9a-f]{64}$`
pub fn is_sha256_digest(s: &str) -> bool {
    s.strip_prefix("sha256:").is_some_and(is_hex64)
}

/// 64 lowercase hexadecimal digits.
pub(crate) fn is_hex64(h: &str) -> bool {
    h.len() == 64 && h.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
}

/// `^-?(0|[1-9][0-9]*)(\.[0-9]+)?$`
pub fn is_decimal_string(s: &str) -> bool {
    let s = s.strip_prefix('-').unwrap_or(s);
    let (int, frac) = match s.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (s, None),
    };
    let digits = |t: &str| !t.is_empty() && t.bytes().all(|c| c.is_ascii_digit());
    let int_ok = int == "0" || (digits(int) && !int.starts_with('0'));
    int_ok && frac.is_none_or(digits)
}

/// `^[0-9]+$`
pub fn is_digit_string(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit())
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// A string with `minLength` (counted in code points, as JSON Schema does).
pub(crate) fn string(kind: &'static str, path: &str, v: &Value, min_len: usize) -> Result<String> {
    let s = v.as_str().ok_or_else(|| {
        ForgeError::schema(
            kind,
            path,
            format!("expected a string, found {}", type_name(v)),
        )
    })?;
    if s.chars().count() < min_len {
        return Err(ForgeError::schema(
            kind,
            path,
            format!("string shorter than minLength {min_len}"),
        ));
    }
    Ok(s.to_string())
}

/// A string that matches one of the PKG patterns.
pub(crate) fn pattern(
    kind: &'static str,
    path: &str,
    v: &Value,
    matches: fn(&str) -> bool,
    pattern: &str,
) -> Result<String> {
    let s = string(kind, path, v, 0)?;
    if !matches(&s) {
        return Err(ForgeError::schema(
            kind,
            path,
            format!("{s:?} does not match pattern {pattern}"),
        ));
    }
    Ok(s)
}

/// A non-negative integer with `minimum`.
pub(crate) fn uint(kind: &'static str, path: &str, v: &Value, minimum: u64) -> Result<u64> {
    let n = match v {
        Value::Number(n) => n.as_u64().ok_or_else(|| {
            ForgeError::schema(
                kind,
                path,
                format!("integer {n} is below minimum {minimum}"),
            )
        })?,
        other => {
            return Err(ForgeError::schema(
                kind,
                path,
                format!("expected an integer, found {}", type_name(other)),
            ))
        }
    };
    if n < minimum {
        return Err(ForgeError::schema(
            kind,
            path,
            format!("integer {n} is below minimum {minimum}"),
        ));
    }
    Ok(n)
}

/// A boolean.
pub(crate) fn boolean(kind: &'static str, path: &str, v: &Value) -> Result<bool> {
    v.as_bool().ok_or_else(|| {
        ForgeError::schema(
            kind,
            path,
            format!("expected a boolean, found {}", type_name(v)),
        )
    })
}

/// One value of a string enumeration.
pub(crate) fn enumeration<E: StrEnum>(kind: &'static str, path: &str, v: &Value) -> Result<E> {
    v.as_str().and_then(E::from_wire).ok_or_else(|| {
        ForgeError::schema(
            kind,
            path,
            format!("{v} is not one of {}", E::WIRE.join(", ")),
        )
    })
}

/// An array with `minItems`; each element comes back with its path.
pub(crate) fn array<'a>(
    kind: &'static str,
    path: &str,
    v: &'a Value,
    min_items: usize,
) -> Result<Vec<(String, &'a Value)>> {
    let items = v.as_array().ok_or_else(|| {
        ForgeError::schema(
            kind,
            path,
            format!("expected an array, found {}", type_name(v)),
        )
    })?;
    if items.len() < min_items {
        return Err(ForgeError::schema(
            kind,
            path,
            format!("{} item(s), minItems is {min_items}", items.len()),
        ));
    }
    Ok(items
        .iter()
        .enumerate()
        .map(|(i, item)| (format!("{path}[{i}]"), item))
        .collect())
}

/// Constraints on an array of strings or enumeration values.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ArrayRule {
    /// `minItems`.
    pub min_items: usize,
    /// `uniqueItems`.
    pub unique: bool,
    /// `contains: {const: ...}`.
    pub contains: Option<&'static str>,
}

impl ArrayRule {
    /// No constraint beyond the element type.
    pub(crate) const ANY: ArrayRule = ArrayRule {
        min_items: 0,
        unique: false,
        contains: None,
    };
    /// `minItems: 1`.
    pub(crate) const NON_EMPTY: ArrayRule = ArrayRule {
        min_items: 1,
        unique: false,
        contains: None,
    };
}

fn array_rule(kind: &'static str, path: &str, wire: &[&str], rule: ArrayRule) -> Result<()> {
    if rule.unique {
        for (i, s) in wire.iter().enumerate() {
            if wire[..i].contains(s) {
                return Err(ForgeError::schema(
                    kind,
                    path,
                    format!("uniqueItems: {s:?} appears more than once"),
                ));
            }
        }
    }
    if let Some(required) = rule.contains {
        if !wire.contains(&required) {
            return Err(ForgeError::schema(
                kind,
                path,
                format!("must contain {required:?}"),
            ));
        }
    }
    Ok(())
}

/// An array of strings.
pub(crate) fn strings(
    kind: &'static str,
    path: &str,
    v: &Value,
    rule: ArrayRule,
) -> Result<Vec<String>> {
    let out = array(kind, path, v, rule.min_items)?
        .into_iter()
        .map(|(p, item)| string(kind, &p, item, 0))
        .collect::<Result<Vec<_>>>()?;
    let wire: Vec<&str> = out.iter().map(String::as_str).collect();
    array_rule(kind, path, &wire, rule)?;
    Ok(out)
}

/// An array of enumeration values.
pub(crate) fn enumerations<E: StrEnum>(
    kind: &'static str,
    path: &str,
    v: &Value,
    rule: ArrayRule,
) -> Result<Vec<E>> {
    let items = array(kind, path, v, rule.min_items)?;
    let mut out = Vec::with_capacity(items.len());
    let mut wire = Vec::with_capacity(items.len());
    for (p, item) in items {
        out.push(enumeration::<E>(kind, &p, item)?);
        wire.push(item.as_str().unwrap_or_default());
    }
    array_rule(kind, path, &wire, rule)?;
    Ok(out)
}

/// A JSON object being read against a closed or open property set.
pub(crate) struct Obj<'a> {
    kind: &'static str,
    path: String,
    map: &'a Map<String, Value>,
    asked: Vec<&'static str>,
}

impl<'a> Obj<'a> {
    /// Refuses anything that is not a JSON object, a positional array included.
    pub(crate) fn new(kind: &'static str, path: impl Into<String>, v: &'a Value) -> Result<Self> {
        let path = path.into();
        match v {
            Value::Object(map) => Ok(Obj {
                kind,
                path,
                map,
                asked: Vec::new(),
            }),
            other => Err(ForgeError::schema(
                kind,
                path,
                format!("expected an object, found {}", type_name(other)),
            )),
        }
    }

    /// The path of one of its properties.
    pub(crate) fn at(&self, key: &str) -> String {
        format!("{}.{key}", self.path)
    }

    /// A refusal at one of its properties.
    pub(crate) fn refuse(&self, key: &str, message: impl Into<String>) -> ForgeError {
        ForgeError::schema(self.kind, self.at(key), message)
    }

    /// The underlying map, for open objects.
    pub(crate) fn map(&self) -> &'a Map<String, Value> {
        self.map
    }

    /// Whether the key is present (a present `null` counts).
    pub(crate) fn has(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }

    /// An optional property. Present `null` is returned as `Some(Null)`, so
    /// each reader decides; none of the typed readers below accepts it.
    pub(crate) fn opt(&mut self, key: &'static str) -> Option<&'a Value> {
        self.asked.push(key);
        self.map.get(key)
    }

    /// A required property.
    pub(crate) fn req(&mut self, key: &'static str) -> Result<&'a Value> {
        self.opt(key).ok_or_else(|| {
            ForgeError::schema(
                self.kind,
                self.at(key),
                format!("missing required property `{key}`"),
            )
        })
    }

    /// `additionalProperties: false`: refuses every key no reader asked for.
    pub(crate) fn finish(self) -> Result<()> {
        match self.map.keys().find(|k| !self.asked.contains(&k.as_str())) {
            Some(extra) => Err(ForgeError::schema(
                self.kind,
                format!("{}.{extra}", self.path),
                format!("unknown property `{extra}`"),
            )),
            None => Ok(()),
        }
    }

    pub(crate) fn string(&mut self, key: &'static str, min_len: usize) -> Result<String> {
        let v = self.req(key)?;
        string(self.kind, &self.at(key), v, min_len)
    }

    pub(crate) fn string_opt(
        &mut self,
        key: &'static str,
        min_len: usize,
    ) -> Result<Option<String>> {
        match self.opt(key) {
            Some(v) => string(self.kind, &self.at(key), v, min_len).map(Some),
            None => Ok(None),
        }
    }

    pub(crate) fn pattern(
        &mut self,
        key: &'static str,
        matches: fn(&str) -> bool,
        text: &str,
    ) -> Result<String> {
        let v = self.req(key)?;
        pattern(self.kind, &self.at(key), v, matches, text)
    }

    pub(crate) fn pattern_opt(
        &mut self,
        key: &'static str,
        matches: fn(&str) -> bool,
        text: &str,
    ) -> Result<Option<String>> {
        match self.opt(key) {
            Some(v) => pattern(self.kind, &self.at(key), v, matches, text).map(Some),
            None => Ok(None),
        }
    }

    pub(crate) fn uint(&mut self, key: &'static str, minimum: u64) -> Result<u64> {
        let v = self.req(key)?;
        uint(self.kind, &self.at(key), v, minimum)
    }

    pub(crate) fn uint_opt(&mut self, key: &'static str, minimum: u64) -> Result<Option<u64>> {
        match self.opt(key) {
            Some(v) => uint(self.kind, &self.at(key), v, minimum).map(Some),
            None => Ok(None),
        }
    }

    pub(crate) fn boolean(&mut self, key: &'static str) -> Result<bool> {
        let v = self.req(key)?;
        boolean(self.kind, &self.at(key), v)
    }

    pub(crate) fn boolean_opt(&mut self, key: &'static str) -> Result<Option<bool>> {
        match self.opt(key) {
            Some(v) => boolean(self.kind, &self.at(key), v).map(Some),
            None => Ok(None),
        }
    }

    pub(crate) fn enumeration<E: StrEnum>(&mut self, key: &'static str) -> Result<E> {
        let v = self.req(key)?;
        enumeration(self.kind, &self.at(key), v)
    }

    pub(crate) fn enumeration_opt<E: StrEnum>(&mut self, key: &'static str) -> Result<Option<E>> {
        match self.opt(key) {
            Some(v) => enumeration(self.kind, &self.at(key), v).map(Some),
            None => Ok(None),
        }
    }

    /// `const` with a string value.
    pub(crate) fn const_str(&mut self, key: &'static str, expected: &str) -> Result<()> {
        let v = self.req(key)?;
        if v.as_str() == Some(expected) {
            Ok(())
        } else {
            Err(self.refuse(key, format!("must be the constant {expected:?}, found {v}")))
        }
    }

    /// `const: false`.
    pub(crate) fn const_false(&mut self, key: &'static str) -> Result<()> {
        let v = self.req(key)?;
        if v == &Value::Bool(false) {
            Ok(())
        } else {
            Err(self.refuse(key, format!("must be the constant false, found {v}")))
        }
    }

    pub(crate) fn strings(&mut self, key: &'static str, rule: ArrayRule) -> Result<Vec<String>> {
        let v = self.req(key)?;
        strings(self.kind, &self.at(key), v, rule)
    }

    pub(crate) fn strings_opt(
        &mut self,
        key: &'static str,
        rule: ArrayRule,
    ) -> Result<Option<Vec<String>>> {
        match self.opt(key) {
            Some(v) => strings(self.kind, &self.at(key), v, rule).map(Some),
            None => Ok(None),
        }
    }

    pub(crate) fn enumerations<E: StrEnum>(
        &mut self,
        key: &'static str,
        rule: ArrayRule,
    ) -> Result<Vec<E>> {
        let v = self.req(key)?;
        enumerations(self.kind, &self.at(key), v, rule)
    }

    /// A required array; each element comes back with its path.
    pub(crate) fn array(
        &mut self,
        key: &'static str,
        min_items: usize,
    ) -> Result<Vec<(String, &'a Value)>> {
        let v = self.req(key)?;
        array(self.kind, &self.at(key), v, min_items)
    }

    /// A required nested object.
    pub(crate) fn object(&mut self, key: &'static str) -> Result<Obj<'a>> {
        let v = self.req(key)?;
        Obj::new(self.kind, self.at(key), v)
    }
}

/// Builds the JSON object a contract serialises to.
#[derive(Default)]
pub(crate) struct Out(Map<String, Value>);

impl Out {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn put(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.0.insert(key.to_string(), value.into());
        self
    }

    /// Writes the key only when the value is present: an absent optional
    /// property stays absent.
    pub(crate) fn opt(self, key: &str, value: Option<impl Into<Value>>) -> Self {
        match value {
            Some(v) => self.put(key, v),
            None => self,
        }
    }

    pub(crate) fn done(self) -> Value {
        Value::Object(self.0)
    }
}

/// Declares a wire-string enumeration: the type, `as_str`, `from_wire`, `ALL`,
/// `Display`, `Serialize`, `Into<Value>` and [`StrEnum`].
macro_rules! str_enum {
    ($(#[$meta:meta])* $name:ident { $($variant:ident => $wire:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name {
            $(#[doc = concat!("`", $wire, "`")] $variant),+
        }

        impl $name {
            /// Every value, in schema order.
            pub const ALL: &'static [$name] = &[$($name::$variant),+];

            /// The wire string.
            pub fn as_str(self) -> &'static str {
                match self {
                    $($name::$variant => $wire),+
                }
            }

            /// The value for a wire string.
            pub fn from_wire(s: &str) -> Option<Self> {
                match s {
                    $($wire => Some($name::$variant),)+
                    _ => None,
                }
            }
        }

        impl $crate::contracts::walk::StrEnum for $name {
            const WIRE: &'static [&'static str] = &[$($wire),+];
            fn from_wire(s: &str) -> Option<Self> {
                $name::from_wire(s)
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl serde::Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
                s.serialize_str(self.as_str())
            }
        }

        impl From<$name> for serde_json::Value {
            fn from(v: $name) -> serde_json::Value {
                serde_json::Value::String(v.as_str().to_string())
            }
        }
    };
}
pub(crate) use str_enum;

/// The wire strings of a list of enumeration values.
pub(crate) fn wire_list<E: Into<Value> + Copy>(items: &[E]) -> Value {
    Value::Array(items.iter().map(|e| (*e).into()).collect())
}
