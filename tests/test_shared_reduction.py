"""CLI dispatch and release guard regressions. No observation inputs."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/build"))
import qualify_shared_reduction as shared  # noqa: E402


class ReleaseTest(unittest.TestCase):
    def test_rejects_stale_or_incomplete_qualification(self):
        revision = "a" * 40
        with tempfile.TemporaryDirectory() as work:
            cli = Path(work) / "fixture"
            cli.write_bytes(b"sentinel")
            cli.chmod(0o700)
            record = dict(schema=shared.SCHEMA, revision=revision,
                          checker_sha256=shared.digest(shared.__file__), spack_dag="test",
                          cases={k: sorted(v) for k, v in shared.CASES.items()},
                          probes=shared.PROBES, binaries={k: shared.digest(cli)
                                                        for k in ("citlali", *shared.CASES)})
            shared.verify(record, revision, cli)
            incomplete = copy.deepcopy(record)
            incomplete["cases"]["citlali_forward_map_test"].pop()
            for bad in ({"passed": ["BeamNativeTime"]}, incomplete, dict(record, probes=[]),
                        dict(record, revision="b"*40), dict(record, checker_sha256="old")):
                with self.assertRaises(ValueError):
                    shared.verify(bad, revision, cli)
            cli.write_bytes(b"superseded")
            with self.assertRaises(ValueError):
                shared.verify(record, revision, cli)

    def test_rejects_skipped_or_missing_test(self):
        case = dict(name="test", status="RUN", result="COMPLETED")
        report = dict(tests=1, testsuites=[dict(name="suite", testsuite=[case])])
        shared.check_report(report, ["suite.test"])
        with self.assertRaises(ValueError):
            shared.check_report(report, ["suite.test", "suite.other"])
        case["result"] = "SKIPPED"
        with self.assertRaises(ValueError):
            shared.check_report(report, ["suite.test"])


if __name__ == "__main__":
    binary = Path(sys.argv.pop(1)).resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        shared.probe(binary, Path(tmp))
    unittest.main()
