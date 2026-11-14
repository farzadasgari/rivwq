import argparse

from rivwq import data_runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["gee", "usgs"])
    args = parser.parse_args()
    print(data_runs.current_run(data_runs.load_config(), args.source))


if __name__ == "__main__":
    main()
