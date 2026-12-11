import uuid
import pandas as pd

class ExperimentNode:
    """
    Represents a specific state in the AutoResearch Experiment Tree.
    Retains mutations (df_state), metrics, and model autopsy results.
    """

    def __init__(self, df_state: pd.DataFrame, recall: float, precision: float, 
                 applied_dsl: dict = None, autopsy_report: str = "", parent_id: str = None, depth: int = 0):
        self.node_id = str(uuid.uuid4())[:8]
        self.parent_id = parent_id
        
        # DataFrame state representing all cumulative feature mutations up to this point
        self.df_state = df_state
        
        self.recall = recall
        self.precision = precision
        self.applied_dsl = applied_dsl or {}
        self.autopsy_report = autopsy_report
        self.depth = depth
        
        # Sibling/Children links
        self.children = []

    def add_child(self, child_node):
        self.children.append(child_node)

    def __repr__(self):
        return f"<Node {self.node_id} | Parent: {self.parent_id} | Recall: {self.recall:.4f} | Prec: {self.precision:.4f} | Depth: {self.depth}>"
