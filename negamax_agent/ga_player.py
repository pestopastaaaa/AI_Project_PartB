from referee_modified.game import Player, PlayerColor, Action
from program import Agent

class GAPlayer(Player):
    def __init__(self, color: PlayerColor, weights: dict):
        super().__init__(color)
        self.agent = Agent(color, weights=weights)

    async def action(self) -> Action:
        return self.agent.action()
    
    async def update(self, color: PlayerColor, action: Action):
        self.agent.update(color, action)