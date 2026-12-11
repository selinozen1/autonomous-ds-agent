import io
import sys
import traceback

class PythonExecutor:
    def __init__(self):
        # Shared global state across agent executions
        self.global_state = {}

    def execute(self, code: str) -> dict:
        """
        Executes the given python code in the shared global state.
        Uses compile() first to catch syntax errors with line numbers before exec().
        Returns a dictionary: {"status": "success" | "error", "error": error_message, "output": output_string}
        """
        # Step 1: Compile first — gives clear SyntaxError with line numbers
        try:
            compiled_code = compile(code, filename="<agent_generated>", mode="exec")
        except SyntaxError as e:
            return {
                "status": "error",
                "error": f"SyntaxError at line {e.lineno}: {e.msg}\n  >> {e.text}",
                "output": ""
            }

        # Step 2: Execute compiled bytecode with stdout capture
        old_stdout = sys.stdout
        redirected_output = io.StringIO()
        sys.stdout = redirected_output

        try:
            exec(compiled_code, self.global_state)
            output = redirected_output.getvalue()
            return {"status": "success", "error": None, "output": output}
        except Exception as e:
            output = redirected_output.getvalue()
            error_details = str(e) + "\n" + traceback.format_exc()
            return {"status": "error", "error": error_details, "output": output}
        finally:
            # Always restore stdout, even if a nested exception occurs
            sys.stdout = old_stdout
