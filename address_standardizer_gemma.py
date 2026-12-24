"""
Address standardization with the Sikkim Address Parser API (FastAPI app in ./app).

API response used (POST /v1/parse):
    {"request_id": ..., "result": {flat keys...}, "warnings": [...], "meta": {"model", "latency_ms", ...}}

  1. Fetch records from golden_record_department_shared_attributes
     where record_status = 'STANDARDIZED'
  2. Send house_number_name to the parser API  (POST /v1/parse; PARSER_URL in .env)
  3. Map parsed_address to the std_* columns of gc_1_standardized_records
  4. UPDATE the gc_1 row with fk_grdsa_id = source id
     (no such row -> record SKIPPED: no insert, status unchanged)
  5. Set record_status of the source record to 'ADDRESS_STANDARDIZED'

  Steps 4 + 5 run in ONE transaction per record: both succeed or neither.
  Without --write nothing is saved (dry run).

Before running: start the API in another terminal ->  uvicorn app.main:app --port 8000
Optional .env keys: PARSER_URL, PARSER_API_KEY (if the API has API_KEYS), PARSER_TIMEOUT_SEC

Usage
  python address_standardizer_gemma.py                         dry run, all STANDARDIZED records
  python address_standardizer_gemma.py --limit 5               dry run, 5 records
  python address_standardizer_gemma.py --model gemma4:e4b      use a more accurate model
  python address_standardizer_gemma.py --write                 save to DB
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

import psycopg
from psycopg.rows import dict_row

# ---------------- CONFIG ----------------
from db_config import get_db_config

DB_CONFIG = get_db_config()     # from .env (see db_config.py)

TABLE_NAME = "golden_record_department_shared_attributes"
STATUS_VALUE = "STANDARDIZED"

TARGET_TABLE = "gc_1_standardized_records"
NEW_STATUS_VALUE = "ADDRESS_STANDARDIZED"

# Sikkim Address Parser API (FastAPI app in ./app). Values come from .env / environment
# (get_db_config() above has already loaded .env into os.environ).
PARSER_URL = os.environ.get("PARSER_URL", "http://127.0.0.1:8000/v1/parse")
PARSER_API_KEY = os.environ.get("PARSER_API_KEY", "")   # sent as X-API-Key when API_KEYS is set on the API
PARSER_TIMEOUT_SEC = int(os.environ.get("PARSER_TIMEOUT_SEC", "300"))
PARSER_MODEL = None               # the API picks the model from its own OLLAMA_MODEL setting

# Existing gc_1 rows store values in UPPERCASE ('NAMCHI', 'H NO 4'); keep the same style
UPPERCASE_OUTPUT = True

STANDARDIZATION_VERSION = "gemma-parser-v1"   # column is varchar(20)
RUN_USER = "address_std_job"
# ----------------------------------------

# gc_1 column -> max length (from the table definition); longer values are
# NOT cut silently: the record is reported as failed instead.
TARGET_COLUMN_MAX_LEN = {
    "std_house_number_name": 150,
    "std_ward_locality_landmark": 200,
    "std_village_town": 150,
    "std_gpu_ward": 150,
    "std_block_bac": 150,
    "std_sub_division": 150,
    "std_district": 20,
    "std_pin_code": 6,
}


# ------------------------------ DB reads ------------------------------

def status_column_max_len(cur):
    """Length of record_status, read from the DB (it was 12, the DB team widened it)."""
    cur.execute("""
        SELECT character_maximum_length
        FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = %s AND column_name = 'record_status'
    """, [TABLE_NAME])
    row = cur.fetchone()
    return row["character_maximum_length"] if row else None


def fetch_standardized_records(cur, limit=None):
    """Fetch id, department, house_number_name of records whose record_status is STANDARDIZED."""
    query = f"""
        SELECT id, department, house_number_name
        FROM {TABLE_NAME}
        WHERE record_status = %s
        ORDER BY id
    """
    params = [STATUS_VALUE]
    if limit:
        query += " LIMIT %s"
        params.append(limit)
    cur.execute(query, params)
    return cur.fetchall()


def gc1_row_exists(conn, record_id):
    """True if gc_1_standardized_records already has a row for this source record."""
    with conn.cursor() as cur:
        cur.execute(f"SELECT 1 FROM {TARGET_TABLE} WHERE fk_grdsa_id = %s", [record_id])
        found = cur.fetchone() is not None
    conn.commit()   # end the read transaction
    return found


# ------------------------------ parser API ------------------------------

class ParserApiError(Exception):
    pass


def call_address_parser(address_text, model=None):
    """POST {"address": ...} to the parser API (/v1/parse).

    The API answers {"request_id", "result": {...}, "warnings": [...], "meta": {"model", "latency_ms"}};
    this returns it in the shape the rest of this script uses:
    {"parsed_address", "flags", "model", "time_ms"}.
    """
    if model:
        print(f"  note: --model {model} ignored; the API uses its own OLLAMA_MODEL setting")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if PARSER_API_KEY:
        headers["X-API-Key"] = PARSER_API_KEY
    req = urllib.request.Request(
        PARSER_URL,
        data=json.dumps({"address": address_text}).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=PARSER_TIMEOUT_SEC) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # the API answers errors as {"error": {"code": ..., "message": ...}, "request_id": ...}
        text = e.read().decode("utf-8", "replace")
        try:
            err = json.loads(text).get("error")
            if isinstance(err, dict):
                text = f"{err.get('code')}: {err.get('message')}"
        except (ValueError, AttributeError):
            pass
        raise ParserApiError(f"HTTP {e.code} {text}")
    except urllib.error.URLError as e:
        raise ParserApiError(f"cannot reach {PARSER_URL} ({e.reason}). "
                             f"Is the API running? (uvicorn app.main:app --port 8000)")
    except TimeoutError:
        raise ParserApiError(f"no answer within {PARSER_TIMEOUT_SEC} s")
    except json.JSONDecodeError as e:
        raise ParserApiError(f"response is not JSON: {e}")

    if not isinstance(data.get("result"), dict):
        raise ParserApiError("response has no 'result' object")
    meta = data.get("meta") or {}
    return {
        "parsed_address": data["result"],
        "flags": data.get("warnings") or [],
        "model": meta.get("model"),
        "time_ms": meta.get("latency_ms"),
    }


# ------------------------------ mapping ------------------------------

def _clean(value):
    """Strip text, empty -> None, optional UPPERCASE."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text.upper() if UPPERCASE_OUTPUT else text


def _join(*values):
    """Join the non-empty values with ', ' (lists are flattened), no repeats."""
    parts = []
    for v in values:
        for item in (v if isinstance(v, list) else [v]):
            if item and str(item).strip() and str(item).strip() not in parts:
                parts.append(str(item).strip())
    return ", ".join(parts) or None


def map_parser_response(parsed):
    """
    parsed_address (Gemma API) -> gc_1_standardized_records columns.

      std_house_number_name      <- house_number (else flat / quarter / shop / room / plot),
                                    floor, building_name
      std_ward_locality_landmark <- bazar, road, landmark, locality[]
      std_village_town           <- village (else municipality)
      std_gpu_ward               <- gram_panchayat (else ward)
      std_block_bac              <- block
      std_sub_division           <- sub_district
      std_district               <- district
      std_pin_code               <- pincode

    Not stored (gc_1 has no column for them): state, zila_panchayat,
    post_office, care_of, and municipality when village is present.
    """
    unit = (parsed.get("house_number") or parsed.get("flat") or parsed.get("quarter")
            or parsed.get("shop") or parsed.get("room") or parsed.get("plot"))

    return {
        "std_house_number_name": _clean(_join(unit, parsed.get("floor"), parsed.get("building_name"))),
        "std_ward_locality_landmark": _clean(_join(parsed.get("bazar"), parsed.get("road"),
                                                   parsed.get("landmark"), parsed.get("locality"))),
        "std_village_town": _clean(parsed.get("village") or parsed.get("municipality")),
        "std_gpu_ward": _clean(parsed.get("gram_panchayat") or parsed.get("ward")),
        "std_block_bac": _clean(parsed.get("block")),
        "std_sub_division": _clean(parsed.get("sub_district")),
        "std_district": _clean(parsed.get("district")),
        "std_pin_code": _clean(parsed.get("pincode")),
    }


def check_lengths(std_values):
    """Return a list of problems for values longer than their column allows."""
    problems = []
    for col, value in std_values.items():
        max_len = TARGET_COLUMN_MAX_LEN[col]
        if value is not None and len(value) > max_len:
            problems.append(f"{col}: {len(value)} chars > max {max_len} ('{value}')")
    return problems


# ------------------------------ DB write ------------------------------

class NoTargetRow(Exception):
    """gc_1 has no row for this source record: skip it, never insert."""


def save_standardized_address(conn, record, std_values):
    """
    In ONE transaction:
      a) update the gc_1 row of this record (fk_grdsa_id = record id).
         No such row -> NoTargetRow, nothing inserted, record skipped.
      b) set record_status = ADDRESS_STANDARDIZED on the source record.
    If anything fails, both are rolled back.

    A None value keeps the value already stored (COALESCE), so a field the
    parser could not find does not wipe existing data.
    """
    cols = list(std_values.keys())
    with conn.transaction():
        with conn.cursor() as cur:
            set_sql = ", ".join(f"{c} = COALESCE(%s, {c})" for c in cols)
            cur.execute(
                f"""
                UPDATE {TARGET_TABLE}
                SET {set_sql},
                    standardization_version = %s,
                    standardized_at = now(),
                    lst_updt_dt = now(),
                    lst_updt_user = %s,
                    version_no = version_no + 1
                WHERE fk_grdsa_id = %s
                """,
                [std_values[c] for c in cols] + [STANDARDIZATION_VERSION, RUN_USER, record["id"]],
            )
            if cur.rowcount == 0:
                raise NoTargetRow(f"no row in {TARGET_TABLE} with fk_grdsa_id = {record['id']}")

            cur.execute(
                f"""
                UPDATE {TABLE_NAME}
                SET record_status = %s, updated_at = now()
                WHERE id = %s AND record_status = %s
                """,
                [NEW_STATUS_VALUE, record["id"], STATUS_VALUE],
            )
            if cur.rowcount != 1:
                # status changed by someone else meanwhile: undo everything
                raise RuntimeError(f"source record is no longer '{STATUS_VALUE}', nothing saved")


# ------------------------------ main ------------------------------

def main():
    ap = argparse.ArgumentParser(description="Standardize addresses with the Gemma parser API")
    ap.add_argument("--limit", type=int, default=None, help="max records to process")
    ap.add_argument("--model", default=PARSER_MODEL, help="Ollama model (default: the API's default)")
    ap.add_argument("--write", action="store_true",
                    help=f"save into {TARGET_TABLE} and set status (default: dry run)")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    mode = "WRITE" if args.write else "DRY RUN (nothing is saved)"
    print(f"\n========== ADDRESS STANDARDIZATION (Gemma) | {mode} ==========")
    print(f"Parser API: {PARSER_URL} | model: {args.model or 'API default'}")
    ok, failed, skipped = 0, 0, 0

    try:
        with psycopg.connect(**DB_CONFIG, row_factory=dict_row) as conn:
            print("SUCCESS: PostgreSQL connected!")
            if not args.write:
                conn.read_only = True   # dry run: DB refuses any write

            with conn.cursor() as cur:
                max_len = status_column_max_len(cur)
                if max_len is not None and len(NEW_STATUS_VALUE) > max_len:
                    print(f"\nCONFIG ERROR: '{NEW_STATUS_VALUE}' is {len(NEW_STATUS_VALUE)} chars, "
                          f"record_status allows only {max_len}. Nothing done.")
                    return 1
                records = fetch_standardized_records(cur, args.limit)
            conn.commit()   # close the read transaction before per-record transactions
            print(f"Records with record_status = '{STATUS_VALUE}': {len(records)}")

            for record in records:
                rec_id = record["id"]
                address_text = (record["house_number_name"] or "").strip()

                if not address_text:
                    print(f"\n[SKIP] {rec_id}: house_number_name is empty")
                    skipped += 1
                    continue

                print(f"\n[{rec_id}] house_number_name: {address_text}")

                try:
                    response = call_address_parser(address_text, args.model)
                except ParserApiError as e:
                    print(f"  [API ERROR] {e}")
                    failed += 1
                    continue

                parsed = response["parsed_address"]
                print(f"  parsed in {response.get('time_ms')} ms with {response.get('model')}")
                print("  parsed_address (non-empty):")
                for key, value in parsed.items():
                    if value:
                        print(f"    {key:<15} = {value}")
                for flag in response.get("flags") or []:
                    print(f"    flag: {flag}")

                std_values = map_parser_response(parsed)
                print(f"  values for {TARGET_TABLE}:")
                for col, value in std_values.items():
                    print(f"    {col:<28} = {value}")

                problems = check_lengths(std_values)
                if problems:
                    print("  [NOT SAVED] value too long for column:")
                    for p in problems:
                        print(f"    {p}")
                    failed += 1
                    continue

                if not gc1_row_exists(conn, rec_id):
                    print(f"  [SKIP] no row in {TARGET_TABLE} for this id: "
                          f"nothing inserted, status stays '{STATUS_VALUE}'")
                    skipped += 1
                    continue

                if not args.write:
                    print(f"  [DRY RUN] would update {TARGET_TABLE} row "
                          f"and set record_status = '{NEW_STATUS_VALUE}'")
                    ok += 1
                    continue

                try:
                    save_standardized_address(conn, record, std_values)
                    print(f"  [SAVED] {TARGET_TABLE} row updated, record_status -> '{NEW_STATUS_VALUE}'")
                    ok += 1
                except NoTargetRow as e:
                    print(f"  [SKIP] {e}: nothing saved")
                    skipped += 1
                except Exception as e:
                    print(f"  [DB ERROR] nothing saved for this record: {e}")
                    failed += 1

        print("\nDatabase connection closed.")

    except Exception as e:
        print("\nDatabase Error:", e)
        return 1

    print("\n========== SUMMARY ==========")
    print(f"OK: {ok} | Failed: {failed} | Skipped: {skipped} | mode: {mode}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
