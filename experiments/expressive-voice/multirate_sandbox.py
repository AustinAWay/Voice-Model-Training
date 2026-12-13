"""Private Darian sandbox. Only the approved direct file can initialize it."""

import argparse
from pathlib import Path

import torch

from darian_project import Comparison
from darian_voca import ASSETS
from voice_tester import create_server

HERE = Path(__file__).parent


class Session:
    def __init__(self, comparison=None):
        self.comparison = comparison

    def load(self, data):
        if self.comparison is not None:
            raise ValueError("Darian is already loaded. Refresh the page.")
        self.comparison = Comparison.from_bundle(data, ASSETS / "phonemizer/lexicon.tsv")

    def page(self, template):
        if self.comparison is None:
            return (HERE / "connect_darian.html").read_text()
        options = "".join(f'<option value="{s}">{s.capitalize()}</option>' for s in self.comparison.styles)
        return (
            template.replace("DARIAN_STYLES", options.replace('value="curious"', 'value="curious" selected'))
            .replace("COMPACT_TOTAL", f"{self.comparison.counts['compact'] / 1e6:.2f}M")
            .replace("ORIGINAL_TOTAL", f"{self.comparison.counts['original'] / 1e6:.2f}M")
        )

    def say(self, text, style, mode):
        if self.comparison is None:
            raise ValueError("Reload the page and connect Darian first.")
        return self.comparison.say(text, style, mode)


def project_server(session, host, port):
    choices = [("compact", "Compact"), ("original", "Original")]
    return create_server(
        session,
        port,
        host=host,
        styles_list=[],
        choices=choices,
        setup=session,
        comparison_paths=choices,
        title="Darian",
        comparison_template=HERE / "multirate_sandbox.html",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=3000)
    args = p.parse_args()
    torch.set_num_threads(2)
    with project_server(Session(), args.host, args.port) as server:
        print("Waiting for the project voice", server.server_address, flush=True)
        server.serve_forever()
