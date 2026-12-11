from __future__ import annotations

from video_cut_joiner import App, RoundedButton


def _walk(widget):
    for child in widget.winfo_children():
        yield child
        yield from _walk(child)


def main() -> None:
    # Avoid external runtime discovery in a pure layout test.
    App._resolve_tools = lambda self: None  # type: ignore[method-assign]
    App._initialize_embedded_player = lambda self: None  # type: ignore[method-assign]
    App._setup_drag_drop = lambda self: None  # type: ignore[method-assign]

    app = App()
    try:
        app.geometry("1240x800+0+0")
        # TkDND-backed roots on Windows may need one full event-loop pass before
        # widgets nested inside a Panedwindow report their mapped geometry.
        app.update()
        app._apply_responsive_layout()
        app.update()
        large_timeline_height = app.timeline_canvas.winfo_height()
        large_button_height = app.play_button.winfo_height()

        app.geometry("900x580+0+0")
        app.update()
        app._apply_responsive_layout()
        app.update()
        width = app.winfo_width()
        height = app.winfo_height()
        assert width >= 900 and height >= 580

        problems: list[str] = []
        for parent in [app, *_walk(app)]:
            parent_width = parent.winfo_width()
            parent_height = parent.winfo_height()
            for child in parent.winfo_children():
                if not child.winfo_ismapped():
                    continue
                x, y = child.winfo_x(), child.winfo_y()
                child_width, child_height = child.winfo_width(), child.winfo_height()
                if x < -3 or y < -3 or x + child_width > parent_width + 3 or y + child_height > parent_height + 3:
                    problems.append(f"{child} clipped inside {parent}")
        assert not problems, problems

        mapped_buttons = [
            widget for widget in _walk(app)
            if (
                widget.winfo_class() in {"TButton", "Button"}
                or isinstance(widget, RoundedButton)
            ) and widget.winfo_ismapped()
        ]
        assert len(mapped_buttons) >= 18, f"Too few visible controls: {len(mapped_buttons)}"
        assert all(button.winfo_width() >= 30 and button.winfo_height() >= 20 for button in mapped_buttons)

        labels = {str(button.cget("text")) for button in mapped_buttons}
        for required in {
            "−1 min", "−20 sec", "+20 sec", "+1 min", "SET IN  [I]", "SET OUT  [O]",
            "−5 sec", "+5 sec", "−10 sec", "+10 sec", "▶",
            "Undo  [Ctrl+Z]", "Redo  [Ctrl+Y]", "Export Video",
        }:
            assert required in labels, f"Missing navigation control: {required}"

        navigation = {
            str(widget.cget("text")): widget for widget in mapped_buttons
            if str(widget.cget("text")) in {
                "−1 min", "+1 min", "−20 sec", "+20 sec", "−10 sec", "+10 sec",
                "−5 sec", "+5 sec",
            }
        }
        for negative, positive in [
            ("−1 min", "+1 min"), ("−20 sec", "+20 sec"),
            ("−10 sec", "+10 sec"), ("−5 sec", "+5 sec"),
        ]:
            assert navigation[negative].master == navigation[positive].master
            assert navigation[negative].winfo_y() == navigation[positive].winfo_y()
            assert navigation[negative].winfo_x() < navigation[positive].winfo_x()

        jump_order = ["−20 sec", "−10 sec", "+10 sec", "+20 sec"]
        assert [navigation[label].winfo_x() for label in jump_order] == sorted(
            navigation[label].winfo_x() for label in jump_order
        ), "20-second controls must sit outside the 10-second controls."
        for outer, inner in [("−20 sec", "−5 sec"), ("+20 sec", "+5 sec")]:
            assert navigation[outer].master == navigation[inner].master
            assert navigation[outer].winfo_height() > navigation[inner].winfo_height()
            assert navigation[outer].winfo_y() <= navigation[inner].winfo_y()

        minute_left = navigation["−1 min"]
        minute_right = navigation["+1 min"]
        assert minute_left.winfo_width() + minute_right.winfo_width() >= app.jump_row.winfo_width() - 14

        primary = {
            str(widget.cget("text")): widget for widget in mapped_buttons
            if str(widget.cget("text")) in {"SET IN  [I]", "▶", "SET OUT  [O]"}
        }
        primary_order = ["SET IN  [I]", "▶", "SET OUT  [O]"]
        assert len({str(primary[label].master) for label in primary_order}) == 1
        assert [primary[label].winfo_x() for label in primary_order] == sorted(
            primary[label].winfo_x() for label in primary_order
        )
        for index, label in enumerate(primary_order):
            button = primary[label]
            if label == "▶":
                assert button.winfo_width() >= 44 and button.winfo_height() >= 30
            else:
                assert button.winfo_width() >= 70 and button.winfo_height() >= 40
            if index:
                previous = primary[primary_order[index - 1]]
                assert button.winfo_x() - (previous.winfo_x() + previous.winfo_width()) >= 6

        assert primary["▶"].winfo_height() < primary["SET IN  [I]"].winfo_height()
        assert primary["▶"].winfo_width() < primary["SET IN  [I]"].winfo_width()
        assert str(app.volume_scale.cget("orient")) == "vertical"

        assert app.timeline_canvas.winfo_height() < large_timeline_height
        assert app.play_button.winfo_height() < large_button_height
        assert app.timeline_canvas.winfo_height() >= 36, "Compact timeline became unusably small."

        assert not app.progress_frame.winfo_ismapped(), "Progress UI should stay hidden while idle."
        app.export_active = True
        app.set_busy(True, "Testing export progress")
        app.update_idletasks()
        assert app.progress_frame.winfo_ismapped(), "Progress UI did not appear while busy."

        print("VideoCut Joiner GUI smoke test passed")
        print(f"Responsive test window: {width}x{height}")
        print(f"Visible buttons: {len(mapped_buttons)}")
        print("Large separated In/Play/Out targets: passed")
        print("5s/10s/20s/1min navigation hierarchy: passed")
        print("Responsive control and timeline sizing: passed")
        print("Idle/active progress visibility: passed")
    finally:
        app.destroy()


if __name__ == "__main__":
    main()
