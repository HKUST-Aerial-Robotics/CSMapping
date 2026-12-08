"""Train and evaluate the nuScenes crowdsourced mapping priors."""


def main(argv=None):
    from .cli import main as run

    return run(argv)
