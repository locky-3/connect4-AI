import copy
import pickle
import random

from nn import NeuralNetwork


NUMBER_OF_AGENTS = 100
NUMBER_OF_GENERATIONS = 500

# Każda runda oznacza:
# - jedną grę jako X
# - rewanż jako O
GAMES_PER_GENERATION = 10

ELITE_COUNT = 10
SURVIVOR_COUNT = 30
MUTATION_RATE = 0.02

MODEL_FILE = "best_agent.pkl"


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

    def valid_moves(self):
        return [
            column
            for column in range(self.COLUMNS)
            if self.board[0][column] == " "
        ]

    def is_draw(self):
        return (
            self.winner is None
            and len(self.valid_moves()) == 0
        )

    def move(self, column):
        if self.winner is not None:
            return False

        if not isinstance(column, int):
            return False

        if not 0 <= column < self.COLUMNS:
            return False

        highest_empty_row = -1

        for row in range(self.ROWS):
            if self.board[row][column] == " ":
                highest_empty_row = row

        # Kolumna jest pełna
        if highest_empty_row == -1:
            return False

        self.board[highest_empty_row][column] = (
            self.current_player
        )

        if self.check_winner():
            self.winner = self.current_player
        else:
            self.current_player = (
                "O"
                if self.current_player == "X"
                else "X"
            )

        return True

    def check_winner(self):
        player = self.current_player

        # Poziomo
        for row in range(self.ROWS):
            for column in range(self.COLUMNS - 3):
                if (
                    self.board[row][column] == player
                    and self.board[row][column + 1] == player
                    and self.board[row][column + 2] == player
                    and self.board[row][column + 3] == player
                ):
                    return True

        # Pionowo
        for row in range(self.ROWS - 3):
            for column in range(self.COLUMNS):
                if (
                    self.board[row][column] == player
                    and self.board[row + 1][column] == player
                    and self.board[row + 2][column] == player
                    and self.board[row + 3][column] == player
                ):
                    return True

        # Skos: lewy górny → prawy dolny
        for row in range(self.ROWS - 3):
            for column in range(self.COLUMNS - 3):
                if (
                    self.board[row][column] == player
                    and self.board[row + 1][column + 1] == player
                    and self.board[row + 2][column + 2] == player
                    and self.board[row + 3][column + 3] == player
                ):
                    return True

        # Skos: lewy dolny → prawy górny
        for row in range(3, self.ROWS):
            for column in range(self.COLUMNS - 3):
                if (
                    self.board[row][column] == player
                    and self.board[row - 1][column + 1] == player
                    and self.board[row - 2][column + 2] == player
                    and self.board[row - 3][column + 3] == player
                ):
                    return True

        return False

    def encode(self, player):
        """
        Zwraca 84 wejścia:

        pierwsze 42:
            pozycje aktualnego gracza

        kolejne 42:
            pozycje przeciwnika
        """

        your_board = []
        opponent_board = []

        for row in self.board:
            for cell in row:
                if cell == player:
                    your_board.append(1.0)
                    opponent_board.append(0.0)

                elif cell == " ":
                    your_board.append(0.0)
                    opponent_board.append(0.0)

                else:
                    your_board.append(0.0)
                    opponent_board.append(1.0)

        encoded = your_board + opponent_board

        if len(encoded) != 84:
            raise RuntimeError(
                f"Expected 84 inputs, got {len(encoded)}"
            )

        return encoded

    def print_board(self):
        print()

        for row in self.board:
            print("|" + "|".join(row) + "|")

        print(" 0 1 2 3 4 5 6")
        print()


def create_agent():
    """
    Obsługuje zarówno wersję NeuralNetwork z __init__,
    jak i wersję wymagającą initialize_weights().
    """

    agent = NeuralNetwork()

    if not hasattr(agent, "weights1"):
        agent.initialize_weights()

    agent.fitness = 0.0

    return agent


def create_population(size):
    return [
        create_agent()
        for _ in range(size)
    ]


def predict_move(agent, board):
    inputs = board.encode(
        board.current_player
    )

    outputs = agent.forward(inputs)

    if len(outputs) != Board.COLUMNS:
        raise RuntimeError(
            f"Expected 7 outputs, got {len(outputs)}"
        )

    valid_columns = board.valid_moves()

    if not valid_columns:
        return None

    best_score = max(
        outputs[column]
        for column in valid_columns
    )

    # Gdy kilka kolumn ma identyczny wynik,
    # wybierz losowo jedną z nich.
    best_columns = [
        column
        for column in valid_columns
        if outputs[column] == best_score
    ]

    return random.choice(best_columns)


def play_game(agent_x, agent_o):
    board = Board()
    move_count = 0

    while (
        board.winner is None
        and not board.is_draw()
        and move_count < 42
    ):
        if board.current_player == "X":
            current_agent = agent_x
        else:
            current_agent = agent_o

        column = predict_move(
            current_agent,
            board,
        )

        if column is None:
            break

        successful_move = board.move(column)

        if not successful_move:
            raise RuntimeError(
                "AI selected an invalid move."
            )

        # Mała kara za każdy ruch.
        # Zachęca do szybszego wygrywania.
        current_agent.fitness -= 0.001

        move_count += 1

    if board.winner == "X":
        agent_x.fitness += 1.0
        agent_o.fitness -= 0.5

    elif board.winner == "O":
        agent_o.fitness += 1.0
        agent_x.fitness -= 0.5

    else:
        # Remis
        agent_x.fitness += 0.1
        agent_o.fitness += 0.1

    return board.winner


def evaluate_population(agents):
    # Fitness zerujemy na początku pokolenia.
    for agent in agents:
        agent.fitness = 0.0

    indexes = list(
        range(len(agents))
    )

    for _ in range(GAMES_PER_GENERATION):
        random.shuffle(indexes)

        for position in range(
            0,
            len(indexes) - 1,
            2,
        ):
            first_index = indexes[position]
            second_index = indexes[position + 1]

            first_agent = agents[first_index]
            second_agent = agents[second_index]

            # Pierwsza gra:
            # pierwszy agent jako X
            play_game(
                first_agent,
                second_agent,
            )

            # Rewanż:
            # pierwszy agent jako O
            play_game(
                second_agent,
                first_agent,
            )


def create_next_generation(agents):
    sorted_agents = sorted(
        agents,
        key=lambda agent: agent.fitness,
        reverse=True,
    )

    survivors = sorted_agents[
        :SURVIVOR_COUNT
    ]

    next_generation = []

    # Najlepsi przechodzą bez zmian.
    for agent in survivors[:ELITE_COUNT]:
        elite = copy.deepcopy(agent)
        elite.fitness = 0.0

        next_generation.append(elite)

    # Pozostałe sieci powstają przez
    # crossover oraz mutacje.
    while len(next_generation) < NUMBER_OF_AGENTS:
        parent1, parent2 = random.sample(
            survivors,
            2,
        )

        child = parent1.crossover(
            parent2,
            entropy=MUTATION_RATE,
        )

        child.fitness = 0.0

        next_generation.append(child)

    return next_generation, sorted_agents


def save_agent(agent, filename=MODEL_FILE):
    with open(filename, "wb") as file:
        pickle.dump(agent, file)


def load_agent(filename=MODEL_FILE):
    with open(filename, "rb") as file:
        return pickle.load(file)


def train():
    if NUMBER_OF_AGENTS < 2:
        raise ValueError(
            "NUMBER_OF_AGENTS must be at least 2."
        )

    if NUMBER_OF_AGENTS % 2 != 0:
        raise ValueError(
            "NUMBER_OF_AGENTS must be even."
        )

    if ELITE_COUNT > SURVIVOR_COUNT:
        raise ValueError(
            "ELITE_COUNT cannot be larger "
            "than SURVIVOR_COUNT."
        )

    if SURVIVOR_COUNT > NUMBER_OF_AGENTS:
        raise ValueError(
            "SURVIVOR_COUNT cannot be larger "
            "than NUMBER_OF_AGENTS."
        )

    agents = create_population(
        NUMBER_OF_AGENTS
    )

    best_ever = None
    best_ever_fitness = float("-inf")

    for generation in range(
        NUMBER_OF_GENERATIONS
    ):
        evaluate_population(agents)

        average_fitness = sum(
            agent.fitness
            for agent in agents
        ) / len(agents)

        agents, ranked_agents = (
            create_next_generation(agents)
        )

        generation_best = ranked_agents[0]
        generation_best_fitness = (
            generation_best.fitness
        )

        print("--------------------------------")
        print(f"Generation: {generation}")
        print(
            "Best fitness: "
            f"{generation_best_fitness:.3f}"
        )
        print(
            "Average fitness: "
            f"{average_fitness:.3f}"
        )
        print("--------------------------------")

        if (
            generation_best_fitness
            > best_ever_fitness
        ):
            best_ever_fitness = (
                generation_best_fitness
            )

            best_ever = copy.deepcopy(
                generation_best
            )

            save_agent(best_ever)

            print(
                f"Saved new best agent: "
                f"{best_ever_fitness:.3f}"
            )

    return best_ever


def play_human(agent):
    board = Board()

    print("Grasz jako X.")
    print("AI gra jako O.")

    while (
        board.winner is None
        and not board.is_draw()
    ):
        board.print_board()

        if board.current_player == "X":
            try:
                column = int(
                    input("Wybierz kolumnę 0-6: ")
                )
            except ValueError:
                print("Podaj liczbę od 0 do 6.")
                continue

            if not board.move(column):
                print("Nieprawidłowy ruch.")
                continue

        else:
            column = predict_move(
                agent,
                board,
            )

            print(
                f"AI wybiera kolumnę {column}"
            )

            board.move(column)

    board.print_board()

    if board.winner == "X":
        print("Wygrałeś!")

    elif board.winner == "O":
        print("AI wygrało.")

    else:
        print("Remis.")


if __name__ == "__main__":
    trained_agent = train()

    print()
    print("Training finished.")
    print(f"Model saved as: {MODEL_FILE}")

    answer = input(
        "Czy chcesz zagrać z AI? (y/n): "
    ).strip().lower()

    if answer == "y":
        play_human(trained_agent)