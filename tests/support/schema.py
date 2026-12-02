"""The schema a database had before the worker existed, and a snapshot of any schema's
catalogue, for the tests that upgrade or repair a database."""

from pathlib import Path

import psycopg

M4_SCHEMA = (Path(__file__).parents[1] / "fixtures" / "schema-m4.sql").read_text(encoding="utf-8")


def create_m4_database(url):
    """Build the M4 schema in the schema that `url` puts first on its search path."""
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(M4_SCHEMA)


def run_in_schema(url, statement):
    """Run `statement`, in which {schema} stands for the schema first on the search path of
    `url`. A test names its tables through it, so that none can resolve to another schema."""
    with psycopg.connect(url, autocommit=True) as conn:
        schema = conn.execute("SELECT current_schema()").fetchone()[0]
        conn.execute(statement.format(schema=f'"{schema}"'))


def catalogue(url):
    """Columns, indexes and constraints of every table in the schema first on the search path
    of `url`, as the catalogue defines them: per table, the columns as name -> (type, not null,
    default), the indexes as name -> definition and the constraints as name -> definition.

    The schema's own name is taken out of the definitions, so two schemas compare equal when
    they are built alike. Dicts, not lists: the order of the columns is not part of a schema
    (a column added later comes last).
    """
    with psycopg.connect(url, autocommit=True) as conn:
        schema = conn.execute("SELECT current_schema()").fetchone()[0]
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = %s ORDER BY tablename",
                (schema,),
            )
        ]
        found = {}
        for table in tables:
            columns = conn.execute(
                "SELECT a.attname, format_type(a.atttypid, a.atttypmod), a.attnotnull,"
                " pg_get_expr(d.adbin, d.adrelid)"
                " FROM pg_attribute a"
                " JOIN pg_class c ON c.oid = a.attrelid"
                " JOIN pg_namespace n ON n.oid = c.relnamespace"
                " LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum"
                " WHERE n.nspname = %s AND c.relname = %s AND a.attnum > 0"
                " AND NOT a.attisdropped",
                (schema, table),
            ).fetchall()
            indexes = conn.execute(
                "SELECT indexname, indexdef FROM pg_indexes"
                " WHERE schemaname = %s AND tablename = %s",
                (schema, table),
            ).fetchall()
            constraints = conn.execute(
                "SELECT k.conname, pg_get_constraintdef(k.oid) FROM pg_constraint k"
                " JOIN pg_class c ON c.oid = k.conrelid"
                " JOIN pg_namespace n ON n.oid = c.relnamespace"
                " WHERE n.nspname = %s AND c.relname = %s",
                (schema, table),
            ).fetchall()
            found[table] = {
                "columns": {
                    name: (kind, notnull, default) for name, kind, notnull, default in columns
                },
                "indexes": {
                    name: definition.replace(f"{schema}.", "") for name, definition in indexes
                },
                "constraints": {
                    name: definition.replace(f"{schema}.", "") for name, definition in constraints
                },
            }
        return found
