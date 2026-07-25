import pickle

from connect4 import play_human


with open("best_agent.pkl", "rb") as file:
    agent = pickle.load(file)

agent.fitness = 0.0

play_human(agent)