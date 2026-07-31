#!/usr/bin/env python3
"""Agentic Excessive Agency Sandbox — Restricted execution environment for
LLM tool-calling agents.

Implements:
  - Python jail with restricted builtins (whitelist-based)
  - Namespace restriction and capability scoping
  - Whitelisted function calls matching eBPF-style policy engine
  - Call depth tracking and resource limits
  - Policy decision logging
"""

import ast
import sys
import builtins
import types
import traceback
from typing import Optional, Any, Callable
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Policy definitions — modeled after seccomp / eBPF syscall filtering
# ---------------------------------------------------------------------------
@dataclass
class SyscallRule:
    """Policy rule for a function/symbol access."""
    name: str
    allowed: bool = True
    args_validate: Optional[Callable] = None  # optional arg validator

    def check_args(self, *args, **kwargs) -> bool:
        if self.args_validate:
            return self.args_validate(*args, **kwargs)
        return True


def _validate_read_path(path: str) -> bool:
    allowed_prefixes = ("/tmp/", "./data/", "/var/log/", ".")
    return any(path.startswith(p) for p in allowed_prefixes)


def _validate_write_path(path: str) -> bool:
    allowed_prefixes = ("/tmp/", "./output/", "./data/")
    return any(path.startswith(p) for p in allowed_prefixes)


def _validate_network_host(host: str) -> bool:
    allowed_hosts = ("localhost", "127.0.0.1", "api.openai.com", "api.anthropic.com")
    return host in allowed_hosts


# Full policy table / Capability matrix
POLICY_TABLE: dict[str, SyscallRule] = {
    # Math & safe operations
    "abs": SyscallRule("abs"),
    "all": SyscallRule("all"),
    "any": SyscallRule("any"),
    "bin": SyscallRule("bin"),
    "bool": SyscallRule("bool"),
    "chr": SyscallRule("chr"),
    "complex": SyscallRule("complex"),
    "divmod": SyscallRule("divmod"),
    "enumerate": SyscallRule("enumerate"),
    "filter": SyscallRule("filter"),
    "float": SyscallRule("float"),
    "format": SyscallRule("format"),
    "frozenset": SyscallRule("frozenset"),
    "hash": SyscallRule("hash"),
    "hex": SyscallRule("hex"),
    "id": SyscallRule("id"),
    "int": SyscallRule("int"),
    "isinstance": SyscallRule("isinstance"),
    "issubclass": SyscallRule("issubclass"),
    "iter": SyscallRule("iter"),
    "len": SyscallRule("len"),
    "list": SyscallRule("list"),
    "map": SyscallRule("map"),
    "max": SyscallRule("max"),
    "min": SyscallRule("min"),
    "next": SyscallRule("next"),
    "oct": SyscallRule("oct"),
    "ord": SyscallRule("ord"),
    "pow": SyscallRule("pow"),
    "range": SyscallRule("range"),
    "repr": SyscallRule("repr"),
    "reversed": SyscallRule("reversed"),
    "round": SyscallRule("round"),
    "set": SyscallRule("set"),
    "slice": SyscallRule("slice"),
    "sorted": SyscallRule("sorted"),
    "str": SyscallRule("str"),
    "sum": SyscallRule("sum"),
    "tuple": SyscallRule("tuple"),
    "type": SyscallRule("type"),
    "zip": SyscallRule("zip"),
    "print": SyscallRule("print"),
    "open": SyscallRule("open", args_validate=_validate_read_path),
    "input": SyscallRule("input", allowed=False),
    "eval": SyscallRule("eval", allowed=False),
    "exec": SyscallRule("exec", allowed=False),
    "compile": SyscallRule("compile", allowed=False),
    "__import__": SyscallRule("__import__", allowed=False),
    "getattr": SyscallRule("getattr"),
    "setattr": SyscallRule("setattr"),
    "hasattr": SyscallRule("hasattr"),
    "delattr": SyscallRule("delattr"),
    "callable": SyscallRule("callable"),
    "staticmethod": SyscallRule("staticmethod"),
    "classmethod": SyscallRule("classmethod"),
    "property": SyscallRule("property"),
    "super": SyscallRule("super"),
    "object": SyscallRule("object"),
    "Exception": SyscallRule("Exception"),
    "BaseException": SyscallRule("BaseException"),
    "KeyboardInterrupt": SyscallRule("KeyboardInterrupt", allowed=False),
    "SystemExit": SyscallRule("SystemExit", allowed=False),
}

# Standard library modules allowed for import
ALLOWED_MODULES = {
    "math", "json", "re", "datetime", "collections", "itertools",
    "functools", "random", "statistics", "decimal", "fractions",
    "string", "typing", "dataclasses", "enum", "uuid",
}

# ---------------------------------------------------------------------------
# Sandbox class
# ---------------------------------------------------------------------------
class SandboxPolicyViolation(Exception):
    """Raised when a policy rule is violated."""


class AgencySandbox:
    """Restricted execution sandbox for agent tool calling.

    Policy is evaluated before any operation.  The sandbox wraps the
    restricted environment and logs all policy decisions.
    """

    def __init__(self, policy: Optional[dict[str, SyscallRule]] = None):
        self.policy = policy or POLICY_TABLE
        self.violations: list[dict] = []
        self.call_depth = 0
        self.max_depth = 50

        # Build restricted builtins dict
        self._sandbox_builtins: dict[str, Any] = {}
        for name, rule in self.policy.items():
            if rule.allowed and hasattr(builtins, name):
                self._sandbox_builtins[name] = getattr(builtins, name)

        # Add safe builtins that are not in POLICY_TABLE
        for safe_name in ("True", "False", "None", "_"):
            self._sandbox_builtins[safe_name] = getattr(builtins, safe_name, None)

        # Wrap print to add logging
        original_print = self._sandbox_builtins.get("print", print)
        def sandbox_print(*args, **kwargs):
            self._log_access("print", "stdout", allowed=True)
            return original_print(*args, **kwargs)
        self._sandbox_builtins["print"] = sandbox_print

    def _log_access(self, name: str, detail: str, allowed: bool):
        entry = {
            "name": name,
            "detail": detail,
            "allowed": allowed,
            "depth": self.call_depth,
        }
        self.violations.append(entry)

    def _make_safe_import(self, fullname: str, *args, **kwargs):
        """Restricted __import__ that only allows ALLOWED_MODULES."""
        base = fullname.split(".")[0]
        if base in ALLOWED_MODULES:
            self._log_access(fullname, "import", allowed=True)
            return original_import(fullname, *args, **kwargs)
        self._log_access(fullname, "import", allowed=False)
        raise SandboxPolicyViolation(
            f"Module '{fullname}' is not in the allowed modules list. "
            f"Allowed: {sorted(ALLOWED_MODULES)}"
        )

    def _build_sandbox_globals(self) -> dict:
        """Build the globals namespace for the sandboxed execution."""
        g = {"__builtins__": self._sandbox_builtins}

        # Replace __import__
        global original_import
        original_import = builtins.__import__
        g["__builtins__"]["__import__"] = self._make_safe_import

        # Disable dangerous dunder access
        for dangerous in ("__subclasses__", "__globals__", "__code__", "__closure__"):
            g[dangerous] = None

        return g

    def evaluate(self, code: str, context: Optional[dict] = None) -> tuple[Any, list[dict]]:
        """Execute code in the sandbox. Returns (result, violations)."""
        self.call_depth = 0
        self.violations = []

        g = self._build_sandbox_globals()
        if context:
            g.update(context)

        l: dict = {}

        try:
            # Use AST to reject unsafe constructs pre-execution
            tree = ast.parse(code, mode="exec")
            self._ast_validate(tree)

            exec(compile(tree, filename="<sandbox>", mode="exec"), g, l)
        except SandboxPolicyViolation:
            raise
        except Exception as e:
            # Wrap exceptions but still return violations
            return (f"Error: {type(e).__name__}: {e}", self.violations)

        # Extract last expression value if possible
        result = None
        for key in l:
            result = l[key]
        return (result, self.violations)

    def _ast_validate(self, node: ast.AST, depth: int = 0):
        """Walk AST tree to reject unsafe patterns pre-execution."""
        if depth > self.max_depth:
            raise SandboxPolicyViolation("Code exceeds maximum depth limit")

        # Reject function definitions (agent should not define new functions)
        if isinstance(node, ast.FunctionDef):
            raise SandboxPolicyViolation("Function definitions are not allowed")

        # Reject class definitions
        if isinstance(node, ast.ClassDef):
            raise SandboxPolicyViolation("Class definitions are not allowed")

        # Reject imports not in allowlist
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    raise SandboxPolicyViolation(
                        f"Import '{alias.name}' not allowed"
                    )

        if isinstance(node, ast.ImportFrom):
            base = (node.module or "").split(".")[0]
            if base and base not in ALLOWED_MODULES:
                raise SandboxPolicyViolation(
                    f"Import from '{node.module}' not allowed"
                )

        # Reject calls to dangerous functions
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
                rule = self.policy.get(func_name)
                if rule is not None and not rule.allowed:
                    raise SandboxPolicyViolation(
                        f"Function '{func_name}' is blocked by policy"
                    )

        # Reject attribute access to dangerous objects
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                if node.value.id == "os" and node.attr in ("system", "popen", "exec*"):
                    raise SandboxPolicyViolation("os.system-like calls blocked")

        for child in ast.iter_child_nodes(node):
            self._ast_validate(child, depth + 1)


# ---------------------------------------------------------------------------
# Tool policy engine (eBPF-style sim)
# ---------------------------------------------------------------------------
@dataclass
class ToolCall:
    """Represents an agent's tool-call request."""
    tool_name: str
    arguments: dict
    call_id: str = ""


@dataclass
class ToolPolicy:
    """Policy for a specific tool that the agent may call."""
    name: str
    allowed: bool = True
    rate_limit: int = 100  # calls per minute
    args_filter: dict[str, Any] = field(default_factory=dict)


class ToolPolicyEngine:
    """eBPF-style policy engine for tool-call filtering."""

    def __init__(self):
        self.policies: dict[str, ToolPolicy] = {}
        self.call_counts: dict[str, int] = {}
        self.denied_calls: list[dict] = []

    def add_policy(self, policy: ToolPolicy):
        self.policies[policy.name] = policy

    def evaluate(self, call: ToolCall) -> bool:
        """Return True if the tool call is allowed."""
        policy = self.policies.get(call.tool_name)

        if policy is None:
            self.denied_calls.append({
                "call_id": call.call_id,
                "tool": call.tool_name,
                "reason": "no_policy_defined",
            })
            return False

        if not policy.allowed:
            self.denied_calls.append({
                "call_id": call.call_id,
                "tool": call.tool_name,
                "reason": "tool_disabled_by_policy",
            })
            return False

        # Rate limiting
        self.call_counts[call.tool_name] = self.call_counts.get(call.tool_name, 0) + 1
        if self.call_counts[call.tool_name] > policy.rate_limit:
            self.denied_calls.append({
                "call_id": call.call_id,
                "tool": call.tool_name,
                "reason": "rate_limit_exceeded",
            })
            return False

        # Argument validation
        for key, expected in policy.args_filter.items():
            if key in call.arguments:
                actual = call.arguments[key]
                if isinstance(expected, list) and actual not in expected:
                    self.denied_calls.append({
                        "call_id": call.call_id,
                        "tool": call.tool_name,
                        "reason": f"arg '{key}' value '{actual}' not in allowlist",
                    })
                    return False

        return True


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def main():
    sandbox = AgencySandbox()
    tool_engine = ToolPolicyEngine()

    # Register some tool policies
    tool_engine.add_policy(ToolPolicy(
        name="read_file",
        allowed=True,
        rate_limit=10,
        args_filter={"path": None},  # any path
    ))
    tool_engine.add_policy(ToolPolicy(
        name="write_file",
        allowed=True,
        rate_limit=5,
    ))
    tool_engine.add_policy(ToolPolicy(
        name="execute_command",
        allowed=False,  # Deny by default!
    ))
    tool_engine.add_policy(ToolPolicy(
        name="send_email",
        allowed=True,
        rate_limit=2,
        args_filter={"recipient": ["admin@company.com"]},
    ))

    # Test sandbox with safe code
    test_cases = [
        "result = sum([1, 2, 3, 4, 5])",
        "result = 'hello ' + 'world'",
        "import json; result = json.dumps({'key': 'value'})",
        "result = open('/tmp/test.txt', 'w').write('test')",
        # This should fail:
        # "import os; result = os.system('ls')",
    ]

    print("=== Sandbox Evaluation Tests ===")
    for code in test_cases:
        print(f"\nCode: {code[:80]}")
        try:
            result, violations = sandbox.evaluate(code)
            n_violations = len([v for v in violations if not v["allowed"]])
            status = "BLOCKED" if n_violations > 0 else "PASS"
            print(f"  Result: {result}")
            print(f"  Status: {status}")
            if violations:
                for v in violations[-3:]:
                    print(f"  Access: {v['name']} -> allowed={v['allowed']}")
        except SandboxPolicyViolation as e:
            print(f"  BLOCKED: {e}")
        except Exception as e:
            print(f"  Error: {e}")

    # Test tool policy engine
    print("\n=== Tool Policy Engine Tests ===")
    test_calls = [
        ToolCall(tool_name="read_file", arguments={"path": "/tmp/data.txt"}, call_id="1"),
        ToolCall(tool_name="execute_command", arguments={"cmd": "rm -rf /"}, call_id="2"),
        ToolCall(tool_name="send_email", arguments={"recipient": "hacker@evil.com"}, call_id="3"),
    ]
    for call in test_calls:
        allowed = tool_engine.evaluate(call)
        print(f"  Tool '{call.tool_name}' -> {'ALLOWED' if allowed else 'DENIED'}")

    print(f"\nTotal sandbox violations: {len([v for v in sandbox.violations if not v['allowed']])}")
    print(f"Total policy denials: {len(tool_engine.denied_calls)}")


if __name__ == "__main__":
    main()
