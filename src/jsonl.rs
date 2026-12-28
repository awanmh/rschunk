use std::borrow::Cow;
use std::fmt;

use serde::de::{self, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde_json::Value;

/// Extracted fields from one JSONL object without building a full DOM tree.
pub struct ExtractedFields<'de> {
    pub text: Option<Cow<'de, str>>,
    pub id: Option<Value>,
}

/// Zero-copy `Cow<'de, str>` deserializer (unlike std serde's `Cow` impl,
/// which always allocates `Owned`).
struct BorrowedCowStr<'de>(Cow<'de, str>);

impl<'de> de::Deserialize<'de> for BorrowedCowStr<'de> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct CowVisitor;
        impl<'de> Visitor<'de> for CowVisitor {
            type Value = BorrowedCowStr<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON string")
            }

            fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(BorrowedCowStr(Cow::Borrowed(v)))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(BorrowedCowStr(Cow::Owned(v.to_owned())))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(BorrowedCowStr(Cow::Owned(v)))
            }
        }
        deserializer.deserialize_str(CowVisitor)
    }
}

/// Extracts a string value without allocating on unescaped JSON strings;
/// returns `None` for non-string JSON types.
struct MaybeBorrowedStr;

impl<'de> de::DeserializeSeed<'de> for MaybeBorrowedStr {
    type Value = Option<Cow<'de, str>>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct AnyVisitor;
        impl<'de> Visitor<'de> for AnyVisitor {
            type Value = Option<Cow<'de, str>>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(Some(Cow::Borrowed(v)))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(Some(Cow::Owned(v.to_owned())))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(Some(Cow::Owned(v)))
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
                d.deserialize_any(self)
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(None)
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(None)
            }
        }
        deserializer.deserialize_any(AnyVisitor)
    }
}

/// Selective `DeserializeSeed` visitor that extracts `text_field` (and optional `id_field`)
/// while skipping all other keys via `IgnoredAny`. Duplicate keys follow `serde_json` / Python
/// `json.loads` semantics (last occurrence wins).
pub struct FieldExtractor<'a> {
    pub text_field: &'a str,
    pub id_field: Option<&'a str>,
}

impl<'de, 'a> de::DeserializeSeed<'de> for FieldExtractor<'a> {
    type Value = ExtractedFields<'de>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ExtractVisitor<'a> {
            text_field: &'a str,
            id_field: Option<&'a str>,
        }

        impl<'de, 'a> Visitor<'de> for ExtractVisitor<'a> {
            type Value = ExtractedFields<'de>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut text = None;
                let mut id = None;

                while let Some(key) = map.next_key::<BorrowedCowStr<'de>>()? {
                    if key.0.as_ref() == self.text_field {
                        text = map.next_value_seed(MaybeBorrowedStr)?;
                    } else if self.id_field == Some(key.0.as_ref()) {
                        let val: Value = map.next_value()?;
                        id = Some(val);
                    } else {
                        let _: IgnoredAny = map.next_value()?;
                    }
                }

                Ok(ExtractedFields { text, id })
            }
        }

        deserializer.deserialize_map(ExtractVisitor {
            text_field: self.text_field,
            id_field: self.id_field,
        })
    }
}
