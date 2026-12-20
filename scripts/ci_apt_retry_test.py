# SPDX-License-Identifier: Apache-2.0

"""Exercise CI's APT policy without root, a network, or real delays."""

import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import ci_apt_retry


class AptRetryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parts = self.root / "sources.list.d"
        self.parts.mkdir()
        self.sources = self.root / "sources.list"
        self.call = mock.Mock(return_value=0)
        self.sleep = mock.Mock()
        for patch in (
            mock.patch.dict(os.environ, clear=True),
            mock.patch("subprocess.call", self.call),
            mock.patch("time.sleep", self.sleep),
            mock.patch("sys.stderr", io.StringIO()),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def invoke(self, *args):
        return ci_apt_retry.main(list(args), apt_dir=self.root)

    def test_timeout_switches_immediately_and_keeps_jammy_sources_for_all_steps(self):
        original = "deb http://azure.archive.ubuntu.com/ubuntu/ jammy main\n"
        self.sources.write_text(original)
        self.call.side_effect = [124, 0, 0, 0]
        self.assertEqual(self.invoke("--ubuntu-only", "install", "valgrind"), 0)
        self.sleep.assert_not_called()
        apt = [
            "apt-get",
            "-o",
            f"Dir::Etc::sourcelist={self.sources}",
            "-o",
            "Dir::Etc::sourceparts=-",
        ]
        fetch = ["timeout", "90s"] + apt
        install = ["install", "-y", "valgrind"]
        self.assertEqual(
            self.call.call_args_list,
            [
                mock.call(fetch + ["--download-only"] + install),
                mock.call(fetch + ["update"]),
                mock.call(fetch + ["--download-only"] + install),
                mock.call(apt + ["--no-download"] + install),
            ],
        )
        self.assertEqual(
            self.sources.read_text(),
            "deb https://archive.ubuntu.com/ubuntu/ jammy main\n",
        )
        self.assertEqual((self.root / "sources.list.ci-primary").read_text(), original)

    def test_ordinary_failures_switch_on_third_attempt_and_preserve_other_feeds(self):
        mirrors = [
            self.root / name for name in ("apt-mirrors.txt", "apt-mirrors-security.txt")
        ]
        for path in mirrors:
            path.write_text("http://us-east-1.ec2.archive.ubuntu.com/ubuntu\n")
        ubuntu = self.parts / "ubuntu.sources"
        ubuntu.write_text("URIs: http://security.ubuntu.com/ubuntu/\n")
        vendor = self.parts / "vendor.list"
        original = "deb https://packages.microsoft.com/ubuntu/24.04/prod noble main\n"
        vendor.write_text(original)
        self.call.side_effect = [100, 100, 0]
        self.assertEqual(self.invoke("update"), 0)
        self.assertEqual(self.sleep.call_args_list, [mock.call(10)] * 2)
        self.assertEqual(
            self.call.call_args_list,
            [mock.call(["timeout", "90s", "apt-get", "update"])] * 3,
        )
        for path in mirrors:
            self.assertEqual(path.read_text(), "https://archive.ubuntu.com/ubuntu\n")
        self.assertEqual(
            ubuntu.read_text(), "URIs: https://archive.ubuntu.com/ubuntu/\n"
        )
        self.assertEqual(vendor.read_text(), original)

    def test_deb822_takes_precedence_and_zero_timeout_allows_direct_install(self):
        self.sources.write_text("# Legacy file\n")
        ubuntu = self.parts / "ubuntu.sources"
        ubuntu.write_text("URIs: http://archive.ubuntu.com/ubuntu\n")
        os.environ["CI_APT_DOWNLOAD_TIMEOUT_SECONDS"] = "0"
        self.assertEqual(
            self.invoke("--ubuntu-only", "install", "--no-install-recommends", "cmake"),
            0,
        )
        self.call.assert_called_once_with(
            [
                "apt-get",
                "-o",
                f"Dir::Etc::sourcelist={ubuntu}",
                "-o",
                "Dir::Etc::sourceparts=-",
                "install",
                "-y",
                "--no-install-recommends",
                "cmake",
            ]
        )

    def test_missing_ubuntu_sources_never_enables_every_feed(self):
        self.sources.touch()
        (self.parts / "vendor.list").write_text("deb https://example.com noble main\n")
        self.assertEqual(self.invoke("--ubuntu-only", "update"), 1)
        self.call.assert_not_called()

    def test_later_invocations_keep_the_fallback_and_original_backup(self):
        # Avoid Azure on fresh images, but respect a deliberate switch to it.
        mirrors = self.root / "apt-mirrors.txt"
        mirrors.write_text("http://azure.archive.ubuntu.com/ubuntu\n")
        self.assertEqual(self.invoke("update"), 0)
        self.assertEqual(mirrors.read_text(), "https://archive.ubuntu.com/ubuntu\n")
        original = "http://archive.ubuntu.com/ubuntu\n"
        mirrors.write_text(original)
        self.call.side_effect = [124, 0, 0, 0]
        self.assertEqual(self.invoke("update"), 0)
        self.assertEqual(self.invoke("install", "cmake"), 0)
        self.assertEqual(
            mirrors.read_text(), "http://azure.archive.ubuntu.com/ubuntu\n"
        )
        self.assertEqual(
            (self.root / "apt-mirrors.txt.ci-primary").read_text(), original
        )

    def test_final_download_failure_never_installs_or_sleeps(self):
        os.environ["CI_APT_ATTEMPTS"] = "1"
        os.environ["CI_APT_DOWNLOAD_TIMEOUT_SECONDS"] = "300"
        self.call.return_value = 124
        self.assertEqual(self.invoke("install", "cmake"), 1)
        self.call.assert_called_once_with(
            ["timeout", "300s", "apt-get", "--download-only", "install", "-y", "cmake"]
        )
        self.sleep.assert_not_called()

    def test_failed_fallback_refresh_retries_once_then_stops_before_install(self):
        self.sources.write_text("deb http://archive.ubuntu.com/ubuntu focal main\n")
        os.environ.update(
            CI_APT_FALLBACK_ATTEMPT="1",
            CI_APT_FALLBACK_MIRROR="https://mirror.example.com/ubuntu",
            CI_APT_RETRY_DELAY_SECONDS="2",
        )
        self.call.return_value = 100
        self.assertEqual(self.invoke("install", "cmake"), 1)
        self.sleep.assert_called_once_with(2)
        self.assertEqual(
            self.call.call_args_list,
            [mock.call(["timeout", "90s", "apt-get", "update"])] * 2,
        )
        self.assertEqual(
            self.sources.read_text(),
            "deb https://mirror.example.com/ubuntu focal main\n",
        )

    def test_invalid_commands_do_not_touch_apt(self):
        for args in ([], ["install"], ["update", "extra"], ["remove", "cmake"]):
            with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                self.invoke(*args)
            self.assertEqual(error.exception.code, 2)
        self.call.assert_not_called()
        self.assertFalse((self.root / "apt.conf.d").exists())


if __name__ == "__main__":
    unittest.main()
