import argparse
import json
import os

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read",
                    }
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path of the file to write to",
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file",
                    },
                },
            },
        },
    },
]


def execute_tool(tool_call):
    function_name = tool_call.function.name.lower()
    arguments = json.loads(tool_call.function.arguments)

    if function_name == "read":
        with open(arguments["file_path"], "r", encoding="utf-8") as f:
            return f.read()

    if function_name == "write":
        with open(arguments["file_path"], "w", encoding="utf-8") as f:
            f.write(arguments["content"])

        return f"Successfully wrote to {arguments['file_path']}"

    raise RuntimeError(f"Unknown tool: {function_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", required=True)
    args = parser.parse_args()

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages = [{"role": "user", "content": args.p}]

    while True:
        response = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5", messages=messages, tools=TOOLS
        )

        message = response.choices[0].message
        messages.append(message)

        if not getattr(message, "tool_calls", None):
            print(message.content)
            return

        for tool_call in message.tool_calls:
            result = execute_tool(tool_call)

            messages.append(
                {"role": "tool", "tool_call_id": tool_call.id, "content": result}
            )


if __name__ == "__main__":
    main()
