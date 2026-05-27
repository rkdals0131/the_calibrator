"""Small GUI stylesheet."""


def stylesheet() -> str:
    """Return the application stylesheet."""
    return """
    QWidget { font-size: 12px; }
    QTabWidget::pane { border: 1px solid #c8c8c8; }
    QLabel#statusValue { font-family: monospace; }
    QPushButton { padding: 4px 8px; }
    """
