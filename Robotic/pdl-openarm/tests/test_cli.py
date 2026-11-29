"""CLI smoke tests (no data collection)."""
from pdl_openarm.cli import build_parser, main


def test_parser_has_all_commands():
    parser = build_parser()
    for cmd in ("scene", "sim-check", "collect", "train", "eval", "synthetic", "report"):
        args = parser.parse_args([cmd] + (["--variant", "pdl_full"] if cmd == "train" else []))
        assert args.command == cmd


def test_scene_command_writes_files(tmp_path):
    code = main(["scene", "--dump", str(tmp_path / "scene.xml"),
                 "--preview", str(tmp_path / "preview.png")])
    assert code == 0
    assert (tmp_path / "scene.xml").exists()
    assert (tmp_path / "preview.png").stat().st_size > 1000
