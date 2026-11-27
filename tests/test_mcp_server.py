import asyncio

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from client import Reply, ServingError
from generate_ocsr import QUESTION
from server import create_server

TOOLS = {"image_to_smiles", "analyze_dose_response", "ask_figure", "compare_molecules", "model_info"}


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "mol.png"
    path.write_bytes(b"png")
    return str(path)


def call(server, name, arguments):
    async def go():
        async with Client(server) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(go())


def test_the_five_tools_are_registered_with_descriptions():
    async def go():
        async with Client(create_server(ask=lambda *a: None)) as client:
            return await client.list_tools()

    listed = asyncio.run(go())
    assert {t.name for t in listed} == TOOLS
    assert all(t.description for t in listed)
    by_name = {t.name: t for t in listed}
    assert by_name["analyze_dose_response"].input_schema["required"] == ["image_path", "compound"]


def test_a_tool_call_goes_through_to_the_model_and_returns_structured_data(image):
    seen = []

    def ask(model, path, question):
        seen.append((model, question))
        return Reply("OCC", "stop", 0.1)

    result = call(create_server(ask=ask), "image_to_smiles", {"image_path": image})
    assert result.data["canonical_smiles"] == "CCO" and result.data["valid"] is True
    assert seen == [("task_a", QUESTION)]


def test_a_bad_request_is_a_tool_error_not_a_crash(tmp_path):
    with pytest.raises(ToolError, match="unsupported image type"):
        call(create_server(ask=lambda *a: None), "image_to_smiles", {"image_path": str(tmp_path / "x.gif")})


def test_an_unreachable_model_server_is_a_readable_tool_error(image):
    def ask(model, path, question):
        raise ServingError("cannot reach the server at http://localhost:8000: refused")

    with pytest.raises(ToolError, match="cannot reach the server"):
        call(create_server(ask=ask), "image_to_smiles", {"image_path": image})


def test_model_info_works_with_no_model_server(tmp_path):
    server = create_server(ask=lambda *a: None, base_url="http://127.0.0.1:1", results_dir=tmp_path)
    data = call(server, "model_info", {}).data
    assert data["server_reachable"] is False and data["measured"] is None
