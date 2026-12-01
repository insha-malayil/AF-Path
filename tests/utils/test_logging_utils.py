"""get_logger: a module's __name__ is used as is; other names are placed under af_path."""
from af_path.utils.logging_utils import get_logger


def test_package_module_names_are_not_prefixed_twice():
    assert get_logger("af_path.sampling.pipeline").name == "af_path.sampling.pipeline"
    assert get_logger("af_path").name == "af_path"


def test_other_names_go_under_af_path():
    assert get_logger("run_node_selection").name == "af_path.run_node_selection"
    assert get_logger("af_pathology").name == "af_path.af_pathology"


def test_sampling_and_shared_loggers_carry_their_module_name():
    from af_path.sampling import enrichment, msa_processing, pipeline, plotting
    from af_path.utils import executor_factory, sequence_processing

    for module in (enrichment, msa_processing, pipeline, plotting, executor_factory, sequence_processing):
        assert module.logger.name == module.__name__
