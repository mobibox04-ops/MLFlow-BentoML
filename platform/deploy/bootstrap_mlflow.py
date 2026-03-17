from mlflow.store.db.utils import (
    _safe_initialize_tables,
    create_sqlalchemy_engine_with_retry,
)


DB_URI = "sqlite:////mlflow/mlflow.db"


def main() -> None:
    engine = create_sqlalchemy_engine_with_retry(DB_URI)
    _safe_initialize_tables(engine)


if __name__ == "__main__":
    main()
