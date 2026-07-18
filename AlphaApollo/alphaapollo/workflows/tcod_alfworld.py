"""Native AlphaApollo TCOD ALFWorld workflow entry point.

Unlike the previous bridge this command never invokes Trinity or an external
``run_tcod_alfworld.sh``. It runs the local parquet preprocessing followed by
AlphaApollo's own environment collector, teacher scorer and PPO trainer.
"""

from alphaapollo.workflows import api
from alphaapollo.workflows.common import parse_standard_args


DEFAULT_CONFIG = "examples/configs/tcod_alfworld.yaml"


def main() -> None:
    config, overrides = parse_standard_args(
        description="Run native TCOD temporal curriculum on ALFWorld.",
        default_config=DEFAULT_CONFIG,
    )
    api.rl(config_path=config, extra_overrides=overrides)


if __name__ == "__main__":
    main()
