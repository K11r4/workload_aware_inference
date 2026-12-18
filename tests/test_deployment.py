from experiments.experiment_1.src.engine import configurations


def test_matrix_has_eight_distinct_explicit_configs():
    configs = configurations()
    assert len(configs) == len({c.name for c in configs}) == 8
    for config in configs:
        args = config.arguments()
        assert "--enforce-eager" not in args
        assert ("--calculate-kv-scales" in args) == (config.kv_cache_dtype == "fp8_e4m3")
