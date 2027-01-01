from torch.utils.checkpoint import checkpoint
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_undirected
from torch_geometric.nn import (
    SAGEConv,
    global_mean_pool,
    global_max_pool
)


# ============================================================
# GRAPH NEURAL NETWORK ENCODER
# ============================================================

class CodeShieldGNN(nn.Module):

    def __init__(
        self,
        num_node_types=4096,
        embedding_dim=128,
        hidden_dim=128,
        num_classes=2,
        dropout=0.3
    ):

        super().__init__()

        self.node_embedding = nn.Embedding(
            num_node_types,
            embedding_dim
        )

        self.conv1 = SAGEConv(
            embedding_dim,
            hidden_dim
        )

        self.conv2 = SAGEConv(
            hidden_dim,
            hidden_dim
        )

        self.dropout = dropout

        self.graph_feature_dim = hidden_dim * 2

        self.classifier = nn.Sequential(
            nn.Linear(self.graph_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    
def encode(self, data):

    x = data.x
    edge_index = data.edge_index

    # Convert node types into trainable embeddings.
    x = self.node_embedding(x)

    # Make graph bidirectional and remove duplicate edges.
    edge_index = to_undirected(
        edge_index,
        num_nodes=x.size(0)
    )

    # First GraphSAGE layer.
    if self.training:

        x = checkpoint(
            lambda features: self.conv1(
                features,
                edge_index
            ),
            x,
            use_reentrant=False
        )

    else:

        x = self.conv1(x, edge_index)

    x = F.relu(x)

    x = F.dropout(
        x,
        p=self.dropout,
        training=self.training
    )

    # Second GraphSAGE layer.
    if self.training:

        x = checkpoint(
            lambda features: self.conv2(
                features,
                edge_index
            ),
            x,
            use_reentrant=False
        )

    else:

        x = self.conv2(x, edge_index)

    x = F.relu(x)

    # Identify graph membership.
    batch = getattr(data, "batch", None)

    if batch is None:

        batch = torch.zeros(
            x.size(0),
            dtype=torch.long,
            device=x.device
        )

    # Graph-level aggregation.
    mean_features = global_mean_pool(x, batch)
    max_features = global_max_pool(x, batch)

    graph_features = torch.cat(
        [mean_features, max_features],
        dim=1
    )

    return graph_features


    def forward(self, data):

        graph_features = self.encode(data)

        return self.classifier(graph_features)


# ============================================================
# HYBRID CODESHIELD MODEL
# ============================================================

class CodeShieldHybrid(nn.Module):

    def __init__(
        self,
        codebert_dim=768,
        num_node_types=4096,
        node_embedding_dim=128,
        gnn_hidden_dim=128,
        fusion_dim=256,
        num_classes=2,
        dropout=0.3
    ):

        super().__init__()

        # Structural feature extractor.
        self.gnn = CodeShieldGNN(
            num_node_types=num_node_types,
            embedding_dim=node_embedding_dim,
            hidden_dim=gnn_hidden_dim,
            num_classes=num_classes,
            dropout=dropout
        )

        # Semantic feature projection.
        self.codebert_projection = nn.Sequential(
            nn.Linear(codebert_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # GNN graph representation has 2 * hidden dimensions.
        self.graph_feature_dim = gnn_hidden_dim * 2

        # Combine semantic and structural features.
        combined_dim = self.graph_feature_dim + 128

        self.fusion = nn.Sequential(
            nn.Linear(combined_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.classifier = nn.Linear(
            fusion_dim // 2,
            num_classes
        )

    def forward(self, data, codebert_embeddings):

        # Graph-level structural representation.
        graph_features = self.gnn.encode(data)

        # Semantic representation.
        semantic_features = self.codebert_projection(
            codebert_embeddings
        )

        # Combine both representations.
        combined_features = torch.cat(
            [
                graph_features,
                semantic_features
            ],
            dim=1
        )

        fused_features = self.fusion(
            combined_features
        )

        logits = self.classifier(fused_features)

        return logits
