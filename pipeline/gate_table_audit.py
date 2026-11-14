from pathlib import Path

from rivwq.validation import gate_table_audit


def main() -> None:
    settings = gate_table_audit.load_config()
    tables = gate_table_audit.run(settings)
    provenance = tables["provenance"].set_index("item")["value"]
    print(provenance["table_path"])
    print(provenance["table_sha256"])
    report_dir = Path(settings["report_dir"]).expanduser()
    for path in gate_table_audit.write(tables, report_dir, settings["prefix"]):
        print(path)


if __name__ == "__main__":
    main()
