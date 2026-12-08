from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Box:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def is_valid(self) -> bool:
        coordinates = (self.x_center, self.y_center, self.width, self.height)
        if not all(0.0 <= value <= 1.0 for value in coordinates):
            return False
        if self.width <= 0.0 or self.height <= 0.0:
            return False
        half_width, half_height = self.width / 2, self.height / 2
        tolerance = 1e-6
        return (
            self.x_center - half_width >= -tolerance
            and self.x_center + half_width <= 1.0 + tolerance
            and self.y_center - half_height >= -tolerance
            and self.y_center + half_height <= 1.0 + tolerance
        )

    def to_line(self) -> str:
        return f"{self.class_id} {self.x_center:.6f} {self.y_center:.6f} {self.width:.6f} {self.height:.6f}"

    def to_xyxy(self, image_width: int, image_height: int) -> list[float]:
        return [
            (self.x_center - self.width / 2) * image_width,
            (self.y_center - self.height / 2) * image_height,
            (self.x_center + self.width / 2) * image_width,
            (self.y_center + self.height / 2) * image_height,
        ]


def parse_label_lines(text: str) -> tuple[list[Box], int]:
    boxes, malformed_lines = [], 0
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            malformed_lines += 1
            continue
        try:
            boxes.append(Box(int(float(fields[0])), *(float(value) for value in fields[1:])))
        except ValueError:
            malformed_lines += 1
    return boxes, malformed_lines


def read_label_file(path: Path) -> tuple[list[Box], int]:
    return parse_label_lines(path.read_text())


def write_label_file(path: Path, boxes: list[Box]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(box.to_line() + "\n" for box in boxes))
