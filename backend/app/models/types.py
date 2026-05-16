from sqlalchemy import BigInteger, Integer, JSON
from sqlalchemy.dialects.postgresql import JSONB

JSONBType = JSON().with_variant(JSONB, "postgresql")
BigIntPrimaryKey = BigInteger().with_variant(Integer, "sqlite")
