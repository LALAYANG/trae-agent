# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tool for running regression tests in SWE-bench evaluation."""

import asyncio
import json
import os
import re
import shlex
from pathlib import Path
from typing import override

from trae_agent.tools.base import Tool, ToolCallArguments, ToolExecResult, ToolParameter


# Default test commands for different project types
TEST_COMMANDS = {
    "pytest": "python -m pytest -xvs",
    "django": "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1",
    "sympy": "./bin/test -C --verbose",
    "sphinx": "tox --current-env -epy39 -v --",
}


def _get_instance_id_from_registry() -> str:
    """Read instance ID from the SWE-agent registry."""
    registry_file = Path("/root/.swe-agent-env")
    if registry_file.exists():
        try:
            data = json.loads(registry_file.read_text())
            return data.get("INSTANCE_ID", "")
        except (json.JSONDecodeError, KeyError):
            pass
    return ""


def _detect_framework(instance_id: str) -> str:
    """Detect the test framework based on instance ID."""
    instance_lower = instance_id.lower()
    if instance_lower.startswith("django"):
        return "django"
    elif instance_lower.startswith("sympy"):
        return "sympy"
    elif instance_lower.startswith("sphinx"):
        return "sphinx"
    elif instance_lower.startswith("scikit-learn") or instance_lower.startswith("sklearn"):
        return "pytest"
    elif instance_lower.startswith("matplotlib"):
        return "pytest"
    elif instance_lower.startswith("pylint"):
        return "pytest"
    else:
        return "pytest"


def _detect_test_command(instance_id: str) -> list[str]:
    """Detect the appropriate test command based on instance ID."""
    # Check environment variable first
    env_cmd = os.environ.get("SWE_TEST_CMD", "")
    if env_cmd:
        return shlex.split(env_cmd)

    framework = _detect_framework(instance_id)
    return shlex.split(TEST_COMMANDS.get(framework, TEST_COMMANDS["pytest"]))


def _convert_test_name_for_framework(test_name: str, framework: str) -> str:
    """Convert a dotted test name to the format expected by the test framework."""
    if framework == "sympy":
        return test_name
    elif framework == "django":
        return test_name
    elif framework == "pytest":
        return test_name
    elif framework == "sphinx":
        parts = test_name.split(".")
        file_parts = []
        func_parts = []
        found_test_file = False

        for i, part in enumerate(parts):
            if not found_test_file:
                file_parts.append(part)
                if part.startswith("test_") and i < len(parts) - 1:
                    found_test_file = True
            else:
                func_parts.append(part)

        if func_parts:
            file_path = "/".join(file_parts) + ".py"
            test_func = "::".join(func_parts)
            return f"{file_path}::{test_func}"
        else:
            return "/".join(parts) + ".py"
    else:
        return test_name


def _validate_test_output(stdout: str, stderr: str, returncode: int, framework: str) -> tuple[bool, str]:
    """Validate test output to detect false positives."""
    combined_output = stdout + stderr

    # Check for sympy-specific patterns
    if framework == "sympy":
        match = re.search(r"tests finished:\s*(\d+)\s*passed", combined_output)
        if match and int(match.group(1)) == 0:
            return False, "No tests were actually executed (0 passed)"
        if "collected 0 items" in combined_output.lower():
            return False, "No tests were collected"

    # Check for pytest patterns
    if "collected 0 items" in combined_output or "no tests ran" in combined_output.lower():
        return False, "No tests were collected or ran"

    # Check for common test framework failure patterns
    if returncode != 0:
        return False, f"Non-zero return code: {returncode}"

    return True, ""


class RunRegressionTestTool(Tool):
    """
    A tool that runs predefined regression tests for SWE-bench instances.

    This tool loads test definitions from a JSON file and runs them using
    the appropriate test framework (pytest, django, sympy, etc.).
    """

    def __init__(self, model_provider: str | None = None) -> None:
        super().__init__(model_provider)
        self._test_file = Path(os.environ.get("REGRESSION_TESTS_FILE", "regression_tests/tests.json"))
        self._instance_id: str | None = None
        self._all_tests: dict[str, list[str]] | None = None

    def _get_instance_id(self) -> str:
        """Get the current instance ID."""
        if self._instance_id is None:
            self._instance_id = os.environ.get("SWE_INSTANCE_ID", "") or _get_instance_id_from_registry()
        return self._instance_id

    def _load_tests(self) -> dict[str, list[str]]:
        """Load tests from JSON file."""
        if self._all_tests is None:
            if not self._test_file.exists():
                self._all_tests = {}
            else:
                try:
                    self._all_tests = json.loads(self._test_file.read_text())
                except json.JSONDecodeError:
                    self._all_tests = {}
        return self._all_tests

    def _get_instance_tests(self) -> list[str]:
        """Get tests for the current instance."""
        tests = self._load_tests()
        return tests.get(self._get_instance_id(), [])

    @override
    def get_name(self) -> str:
        return "run_regression_test"

    @override
    def get_description(self) -> str:
        return """Run the predefined regression tests for the current SWE-bench instance.

IMPORTANT: You MUST use this tool to run regression tests.
This tool runs ONLY the related regression tests for this instance.
These tests verify that existing functionality is not broken by your changes.
When called without arguments, it runs all regression tests for the current instance.
Returns detailed output including pass/fail status and error messages.

Usage workflow:
1. BEFORE making changes: Run `run_regression_test` to establish baseline (all tests should pass)
2. AFTER implementing fix: Run `run_regression_test` again to ensure no regression
"""

    @override
    def get_parameters(self) -> list[ToolParameter]:
        # For OpenAI models, all parameters must be required=True
        test_names_required = self.model_provider == "openai"
        timeout_required = self.model_provider == "openai"

        return [
            ToolParameter(
                name="test_names",
                type="string",
                description="Space-separated list of specific test names to run. If not specified, runs all regression tests for the current instance.",
                required=test_names_required,
            ),
            ToolParameter(
                name="timeout",
                type="integer",
                description="Timeout in seconds for test execution. Default is 600 seconds.",
                required=timeout_required,
            ),
        ]

    @override
    async def execute(self, arguments: ToolCallArguments) -> ToolExecResult:
        instance_id = self._get_instance_id()
        if not instance_id:
            return ToolExecResult(
                error="No instance ID found. Set SWE_INSTANCE_ID environment variable or ensure /root/.swe-agent-env exists.",
                error_code=-1,
            )

        # Parse test names if provided
        test_names_arg = arguments.get("test_names")
        if test_names_arg and str(test_names_arg).strip():
            test_names = str(test_names_arg).strip().split()
        else:
            test_names = self._get_instance_tests()

        if not test_names:
            return ToolExecResult(
                output=f"No regression tests found for instance '{instance_id}'.",
                error_code=0,
            )

        # Get timeout
        timeout_arg = arguments.get("timeout")
        timeout = int(timeout_arg) if timeout_arg else 600

        # Detect framework and test command
        framework = _detect_framework(instance_id)
        test_cmd = _detect_test_command(instance_id)

        # Convert test names to framework-specific format
        converted_names = [_convert_test_name_for_framework(name, framework) for name in test_names]

        # Build full command
        cmd = test_cmd + converted_names

        # Get working directory
        cwd = os.environ.get("SWE_REPO_DIR", "/testbed")

        # Build shell command string - run through bash to inherit the same environment as bash tool
        # This ensures we use the virtualenv and all dependencies from the Docker image
        # Note: Instance-specific eval_commands (e.g., LANG exports) are already set
        # in the parent process environment and inherited by this subprocess
        cmd_str = shlex.join(cmd)
        shell_cmd = f"cd {shlex.quote(cwd)} && {cmd_str}"

        try:
            # Run tests through bash shell to inherit environment (same as bash tool)
            process = await asyncio.create_subprocess_shell(
                shell_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                executable="/bin/bash",
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(process.communicate(), timeout=timeout)
                stdout = stdout_bytes.decode("utf-8", errors="replace")
                stderr = stderr_bytes.decode("utf-8", errors="replace")
                returncode = process.returncode or 0
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                return ToolExecResult(
                    error=f"Tests timed out after {timeout} seconds.",
                    error_code=-1,
                )

            # Validate test output
            passed, failure_reason = _validate_test_output(stdout, stderr, returncode, framework)

            # Build result output
            result_lines = [
                f"Instance: {instance_id}",
                f"Framework: {framework}",
                f"Tests run: {len(test_names)}",
                f"Command: {' '.join(cmd)}",
                f"Return code: {returncode}",
                f"Status: {'PASSED' if passed else 'FAILED'}",
            ]

            if failure_reason:
                result_lines.append(f"Failure reason: {failure_reason}")

            result_lines.append("")
            result_lines.append("=== STDOUT ===")
            result_lines.append(stdout if stdout else "(empty)")
            result_lines.append("")
            result_lines.append("=== STDERR ===")
            result_lines.append(stderr if stderr else "(empty)")

            output = "\n".join(result_lines)

            return ToolExecResult(
                output=output,
                error=failure_reason if not passed else None,
                error_code=0 if passed else returncode,
            )

        except FileNotFoundError as e:
            return ToolExecResult(
                error=f"Test command not found: {e}. Working directory: {cwd}",
                error_code=-1,
            )
        except Exception as e:
            return ToolExecResult(
                error=f"Error running tests: {str(e)}",
                error_code=-1,
            )
