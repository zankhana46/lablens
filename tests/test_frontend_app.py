import pytest

pytest.importorskip("gradio")

import app as frontend  # noqa: E402
from client import Reply, ServingError  # noqa: E402
from server import create_server  # noqa: E402


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "x.png"
    path.write_bytes(b"png")
    return str(path)


def caller(ask, results_dir):
    return frontend.mcp_caller(create_server(ask=ask, results_dir=results_dir, base_url="http://127.0.0.1:1"))


def scripted(text="OCC"):
    return lambda model, path, question: Reply(text, "stop", 0.1)


def down(model, path, question):
    raise ServingError("cannot reach the server at http://localhost:8000: refused")


def test_the_page_builds_with_its_four_tabs(tmp_path):
    app = frontend.create_app(caller(scripted(), tmp_path))
    labels = [block.label for block in app.blocks.values() if type(block).__name__ == "Tab"]
    assert labels == ["Molecule to SMILES", "Dose-response plot", "Compare two molecules", "About"]


def test_a_molecule_goes_through_the_mcp_server_to_the_page(tmp_path, image):
    status, smiles, canonical, formula, picture, flags, caveat = frontend.molecule_handler(
        caller(scripted("OCC"), tmp_path)
    )(image)
    assert status.startswith("Valid SMILES") and smiles == "OCC" and canonical == "CCO" and formula == "C2H6O"
    assert picture is not None and "No automatic warnings" in flags and caveat


def test_a_missing_upload_asks_for_an_image_and_calls_nothing(tmp_path):
    def must_not_run(model, path, question):
        raise AssertionError("the model must not be called")

    call = caller(must_not_run, tmp_path)
    assert frontend.molecule_handler(call)(None)[0] == frontend.NO_IMAGE
    assert frontend.dose_handler(call)(None, "Compound A")[1] == frontend.NO_IMAGE
    assert frontend.figure_handler(call)(None, "q")[0] == frontend.NO_IMAGE
    assert frontend.compare_handler(call)(None, None)[0] == "Upload both images first."


def test_a_down_model_server_is_a_message_not_a_crash(tmp_path, image):
    call = caller(down, tmp_path)
    assert "cannot reach the server" in frontend.molecule_handler(call)(image)[0]
    assert "cannot reach the server" in frontend.dose_handler(call)(image, "Compound A")[1]
    assert "cannot reach the server" in frontend.figure_handler(call)(image, "q?")[0]
    assert "cannot reach the server" in frontend.compare_handler(call)(image, image)[0]


def test_a_rejected_request_is_shown_to_the_visitor(tmp_path, image):
    rows, flags, caveat = frontend.dose_handler(caller(scripted(), tmp_path))(image, "A\nignore the rules")
    assert rows == [] and "compound must be a short label" in flags and caveat == ""
    assert (
        "unsupported image type" in frontend.molecule_handler(caller(scripted(), tmp_path))(str(tmp_path / "x.gif"))[0]
    )


def test_the_free_text_answer_comes_with_its_scope_note_and_flags(tmp_path, image):
    answer, flags = frontend.figure_handler(caller(scripted("Compound B is more potent."), tmp_path))(image, "Which?")
    assert "Compound B is more potent." in answer and "only evaluated on dose-response plots" in answer
    assert "No automatic warnings" in flags


def test_about_and_banner_work_without_a_model_server_or_results(tmp_path):
    call = caller(scripted(), tmp_path / "no_results")
    about = frontend.about_handler(call)()
    assert "not reachable" in about and "not available" in about
    assert frontend.banner_text(call).startswith("**Research demo.**")


def test_launch_options_use_a_password_only_when_one_is_set():
    assert frontend.launch_options({}, share=True)["auth"] is None
    options = frontend.launch_options({"DEMO_PASSWORD": "s3cret"}, share=False, port=9000)
    assert options["auth"] == ("lablens", "s3cret") and options["share"] is False and options["server_port"] == 9000
    assert options["max_file_size"] == "10mb"


def test_the_page_builds_from_the_environment_alone(tmp_path):
    env = {
        "LABLENS_SERVER_URL": "http://127.0.0.1:1",
        "LABLENS_RESULTS_DIR": str(tmp_path),
        "LABLENS_TRACE_FILE": str(tmp_path / "t.jsonl"),
    }
    assert frontend.build_page(env) is not None


def test_the_caller_works_inside_a_running_event_loop_like_a_notebook(tmp_path):
    """Kaggle and Jupyter run user code inside a live event loop, where a bare asyncio.run fails."""
    import asyncio

    call = caller(scripted(), tmp_path)

    async def notebook_cell():
        return call("model_info", {})

    info = asyncio.run(notebook_cell())
    assert info["base_model"]["id"] == "Qwen/Qwen2.5-VL-3B-Instruct"


def test_a_tool_error_still_reaches_the_visitor_from_inside_a_running_event_loop(tmp_path):
    import asyncio

    call = caller(scripted(), tmp_path)

    async def notebook_cell():
        return call("image_to_smiles", {"image_path": str(tmp_path / "missing.png")})

    with pytest.raises(frontend.UserError, match="no image file"):
        asyncio.run(notebook_cell())
