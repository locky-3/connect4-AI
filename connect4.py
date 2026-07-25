class Board:
    ROWS = 6
    COLUMNS = 7

    def __init__(self):
        self.board = [
            [" " for _ in range(self.COLUMNS)]
            for _ in range(self.ROWS)
        ]
        self.current_player = "X"
        self.winner = None

    def move(self, column):
        if self.winner is not None:
            return False

        if not 0 <= column < self.COLUMNS:
            return False

        highest_row = -1

        for row in range(self.ROWS):
            if self.board[row][column] == " ":
                highest_row = row

        # Kolumna jest pełna
        if highest_row == -1:
            return False

        self.board[highest_row][column] = self.current_player

        if self.check_winner():
            self.winner = self.current_player
        else:
            self.current_player = (
                "O" if self.current_player == "X" else "X"
            )

        return True

    def check_winner(self):
        player = self.current_player

        # Horizontal
        for row in range(self.ROWS):
            for col in range(self.COLUMNS - 3):
                if (
                    self.board[row][col] == player
                    and self.board[row][col + 1] == player
                    and self.board[row][col + 2] == player
                    and self.board[row][col + 3] == player
                ):
                    return True

        # Vertical
        for row in range(self.ROWS - 3):
            for col in range(self.COLUMNS):
                if (
                    self.board[row][col] == player
                    and self.board[row + 1][col] == player
                    and self.board[row + 2][col] == player
                    and self.board[row + 3][col] == player
                ):
                    return True

        # Diagonal: top-left → bottom-right
        for row in range(self.ROWS - 3):
            for col in range(self.COLUMNS - 3):
                if (
                    self.board[row][col] == player
                    and self.board[row + 1][col + 1] == player
                    and self.board[row + 2][col + 2] == player
                    and self.board[row + 3][col + 3] == player
                ):
                    return True

        # Diagonal: bottom-left → top-right
        for row in range(3, self.ROWS):
            for col in range(self.COLUMNS - 3):
                if (
                    self.board[row][col] == player
                    and self.board[row - 1][col + 1] == player
                    and self.board[row - 2][col + 2] == player
                    and self.board[row - 3][col + 3] == player
                ):
                    return True

        return False

    def print_board(self):
        for row in self.board:
            print("|" + "|".join(row) + "|")

        print(" 0 1 2 3 4 5 6")

game = Board()

game.move(0)
game.move(1)
game.move(0)
game.move(1)
game.move(0)
game.move(1)
game.move(0)

game.print_board()
print("Winner:", game.winner)