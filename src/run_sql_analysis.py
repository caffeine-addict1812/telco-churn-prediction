# loads the csv into sqlite, runs the queries from analysis_queries.sql, prints results
import sqlite3
import pandas as pd

DB_PATH = "outputs/churn.db"
CSV_PATH = "data/telco_churn.csv"
SQL_PATH = "sql/analysis_queries.sql"


def load_data(conn):
    df = pd.read_csv(CSV_PATH)
    df.to_sql("customers", conn, if_exists="replace", index=False)
    print(f"Loaded {len(df)} rows into `customers` table.\n")


def split_queries(sql_text):
    # splits the .sql file into individual statements, uses the last comment line as the title
    blocks = [b.strip() for b in sql_text.split(";") if b.strip()]
    return blocks


def run_queries(conn):
    with open(SQL_PATH) as f:
        sql_text = f.read()

    queries = split_queries(sql_text)
    for q in queries:
        # Pull the comment line(s) above the query as a title
        lines = [l for l in q.splitlines() if l.strip()]
        title_lines = [l.lstrip("-").strip() for l in lines if l.strip().startswith("--")]
        query_body = "\n".join(l for l in lines if not l.strip().startswith("--"))
        if not query_body.strip():
            continue
        title = title_lines[-1] if title_lines else "Query"
        print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
        try:
            result = pd.read_sql_query(query_body, conn)
            print(result.to_string(index=False))
        except Exception as e:
            print(f"Error running query: {e}")


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    load_data(conn)
    run_queries(conn)
    conn.close()
    print(f"\nDatabase saved to {DB_PATH}")
