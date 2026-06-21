"""P5 - Autonomous Quant Research Agent."""
from .research_loop import AutonomousResearchAgent
from .decay_detector import AlphaDecayDetector
from .reporter import ResearchReporter

__all__ = ["AutonomousResearchAgent", "AlphaDecayDetector", "ResearchReporter"]
