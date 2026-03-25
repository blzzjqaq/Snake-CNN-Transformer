"""
render.py
---------
贪吃蛇渲染模块。

该模块提供两种渲染方式：
1. `render_text(game)`：终端文本渲染，适合快速调试。
2. `SnakeRenderer`：基于 Pygame 的图形渲染器，适合评估与可视化演示。

设计目标：
- 与游戏逻辑解耦，只依赖 `game` 对象的基础状态字段
- 初始化与关闭流程清晰
- 可在训练后评估阶段直接调用
"""

from __future__ import annotations

from typing import Optional


# 默认颜色配置
DEFAULT_BG_COLOR = (18, 18, 28)
DEFAULT_GRID_COLOR = (42, 42, 58)
DEFAULT_HEAD_COLOR = (95, 235, 140)
DEFAULT_BODY_COLOR = (55, 170, 95)
DEFAULT_FOOD_COLOR = (235, 90, 90)


def render_text(game) -> None:
    """
    使用终端文本方式渲染当前贪吃蛇棋盘。

    输入:
        game: SnakeGame 实例，需至少包含以下属性：
            - width
            - height
            - snake
            - food
            - direction
            - score
            - steps

    输出:
        直接向控制台打印棋盘，其中：
            H: 蛇头
            B: 蛇身
            F: 食物
            .: 空地
    """
    board = [["." for _ in range(game.width)] for _ in range(game.height)]

    if game.food is not None:
        food_row, food_col = game.food
        board[food_row][food_col] = "F"

    for index, (row, col) in enumerate(game.snake):
        board[row][col] = "H" if index == 0 else "B"

    print("=" * (game.width * 2 + 8))
    print(f"Snake Board  | score={game.score} steps={game.steps} dir={game.direction}")
    print("=" * (game.width * 2 + 8))
    print("   " + " ".join(str(col) for col in range(game.width)))

    for row_idx, row in enumerate(board):
        print(f"{row_idx:>2} " + " ".join(row))

    print("Legend: H=head  B=body  F=food  .=empty")
    print()


class SnakeRenderer:
    """基于 Pygame 的贪吃蛇图形渲染器。"""

    def __init__(
        self,
        width: int = 8,
        height: int = 8,
        cell_size: int = 40,
        fps: int = 10,
        bg_color: tuple[int, int, int] = DEFAULT_BG_COLOR,
        grid_color: tuple[int, int, int] = DEFAULT_GRID_COLOR,
        snake_head_color: tuple[int, int, int] = DEFAULT_HEAD_COLOR,
        snake_body_color: tuple[int, int, int] = DEFAULT_BODY_COLOR,
        food_color: tuple[int, int, int] = DEFAULT_FOOD_COLOR,
        window_title: str = "Snake RL",
    ):
        """
        初始化 Pygame 渲染器。

        参数:
            width, height : 棋盘尺寸
            cell_size     : 每个格子的像素大小，例如 40 表示 40x40
            fps           : 渲染帧率上限
            *_color       : 各元素绘制颜色
            window_title  : 窗口标题
        """
        import pygame

        self.pygame = pygame
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.fps = fps

        self.bg_color = bg_color
        self.grid_color = grid_color
        self.snake_head_color = snake_head_color
        self.snake_body_color = snake_body_color
        self.food_color = food_color
        self.window_title = window_title

        self.screen_width = self.width * self.cell_size
        self.screen_height = self.height * self.cell_size

        self._is_initialized = False
        self.screen: Optional[pygame.Surface] = None
        self.clock: Optional[pygame.time.Clock] = None

        self._init_pygame()

    def _init_pygame(self) -> None:
        """初始化 Pygame 资源。"""
        if self._is_initialized:
            return

        self.pygame.init()
        self.screen = self.pygame.display.set_mode((self.screen_width, self.screen_height))
        self.pygame.display.set_caption(self.window_title)
        self.clock = self.pygame.time.Clock()
        self._is_initialized = True

    def render(self, game) -> None:
        """
        根据 `SnakeGame` 当前状态渲染一帧。

        输入:
            game: SnakeGame 实例，需至少包含：
                - width / height
                - snake
                - food
        """
        if not self._is_initialized:
            self._init_pygame()

        self._handle_events()
        assert self.screen is not None
        assert self.clock is not None

        self.screen.fill(self.bg_color)
        self._draw_grid()
        self._draw_food(game)
        self._draw_snake(game)

        self.pygame.display.flip()
        self.clock.tick(self.fps)

    def _handle_events(self) -> None:
        """处理窗口关闭事件，避免界面卡死。"""
        for event in self.pygame.event.get():
            if event.type == self.pygame.QUIT:
                self.close()

    def _draw_grid(self) -> None:
        """绘制棋盘网格线。"""
        assert self.screen is not None

        for x in range(self.width + 1):
            px = x * self.cell_size
            self.pygame.draw.line(
                self.screen,
                self.grid_color,
                (px, 0),
                (px, self.screen_height),
            )

        for y in range(self.height + 1):
            py = y * self.cell_size
            self.pygame.draw.line(
                self.screen,
                self.grid_color,
                (0, py),
                (self.screen_width, py),
            )

    def _draw_food(self, game) -> None:
        """绘制食物。"""
        if game.food is None:
            return

        assert self.screen is not None
        row, col = game.food
        margin = max(3, self.cell_size // 10)
        rect = self.pygame.Rect(
            col * self.cell_size + margin,
            row * self.cell_size + margin,
            self.cell_size - 2 * margin,
            self.cell_size - 2 * margin,
        )
        self.pygame.draw.rect(self.screen, self.food_color, rect, border_radius=6)

    def _draw_snake(self, game) -> None:
        """绘制蛇头与蛇身。"""
        assert self.screen is not None

        for index, (row, col) in enumerate(game.snake):
            color = self.snake_head_color if index == 0 else self.snake_body_color
            margin = max(2, self.cell_size // 14)
            rect = self.pygame.Rect(
                col * self.cell_size + margin,
                row * self.cell_size + margin,
                self.cell_size - 2 * margin,
                self.cell_size - 2 * margin,
            )
            self.pygame.draw.rect(self.screen, color, rect, border_radius=6)

    def close(self) -> None:
        """关闭 Pygame 窗口并释放资源。"""
        if not self._is_initialized:
            return

        self.pygame.quit()
        self.screen = None
        self.clock = None
        self._is_initialized = False


# 向后兼容别名：旧代码仍可继续使用 Renderer。
Renderer = SnakeRenderer
