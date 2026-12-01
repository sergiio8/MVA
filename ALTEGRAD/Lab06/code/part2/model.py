"""Learning on Sets and Graph Generative Models - ALTEGRAD - Nov 2026"""
import torch
from torch import nn
import torch.nn.functional as F

class ConditionalGraphVAE(nn.Module):
    def __init__(self, n_nodes=24, input_dim=2, cond_dim=2, hidden=64, latent=16):
        super().__init__()
        self.n_nodes = n_nodes
        self.latent = latent
        self.msg1 = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.msg2 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.enc_mu = nn.Linear(hidden + cond_dim, latent)
        self.enc_logvar = nn.Linear(hidden + cond_dim, latent)
        self.decoder = nn.Sequential(nn.Linear(latent + cond_dim, hidden * 2), nn.ReLU(),
                                     nn.Linear(hidden * 2, hidden * 2), nn.ReLU(),
                                     nn.Linear(hidden * 2, n_nodes * (n_nodes-1) // 2))
        tri = torch.triu_indices(n_nodes, n_nodes, offset=1)
        self.register_buffer('rows', tri[0])
        self.register_buffer('cols', tri[1])

    def encode(self, A, X, condition):
        # TASK 9
        I = torch.eye(A.size(-1), device=A.device, dtype=A.dtype)
        A_tilde = A + I

        deg = A_tilde.sum(dim=-1)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0

        D_inv_sqrt = torch.diag_embed(deg_inv_sqrt)
        A_norm = D_inv_sqrt @ A_tilde @ D_inv_sqrt

        x = self.msg1(A_norm @ X)
        x = self.msg2(A_norm @ x)

        x = torch.mean(x, dim=1)

        concat = torch.cat((x, condition), dim=-1)

        mu = self.enc_mu(concat)
        logvar = self.enc_logvar(concat)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        # Task 9
        # use the posterior mean for deterministic evaluation.
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode_logits(self, z, condition):
        # Task 9: Concatenate z and the standardized condition and return
        # upper-triangular edge logits (no diagonal entries).
        concat = torch.cat((z, condition), dim=-1)
        logits = self.decoder(concat)
        return logits

    def logits_to_probability(self, logits):
        # Task 10: Build a (B,n,n) symmetric edge-probability
        # matrix from the upper-triangular logits. Set the diagonal to zero.
        # self.rows and self.cols contain the corresponding indices.
        B = logits.size(0)
        n = self.n_nodes
        probs = torch.sigmoid(logits)
        matrix = torch.zeros(B, n, n, device=logits.device, dtype=logits.dtype)
        matrix[:, self.rows, self.cols] = probs
        matrix[:, self.cols, self.rows] = probs
        return matrix

    '''We clearly avoid self loops because we set the probability of an edge which starts and 
    finishes in the same vertex to 0 (diagonal entries of matrix). We also avoid duplicate
    predictions because, as matrix[i, j] and matrix[j, i] represent the same edge in
    undirected graphs, we assign the same probability to both elements in the matrix.'''

    def forward(self, A, X, condition):
        mu, logvar = self.encode(A, X, condition)
        z = self.reparameterize(mu, logvar)
        return self.decode_logits(z, condition), mu, logvar

    @torch.no_grad()
    def sample(self, condition):
        z = torch.randn(condition.size(0), self.latent, device=condition.device)
        P = self.logits_to_probability(self.decode_logits(z, condition))
        tri = torch.triu(torch.bernoulli(P), diagonal=1)
        return tri + tri.transpose(-1, -2)


def loss_function(model, logits, mu, logvar, A, raw_conditions,
                  prop_scales=(0.1, 1.0), beta=0.005, property_weight=0.02):
    # TASK 10: Binary cross entropy on undirected pairs i<j,
    # Return (total_loss, {"recon": ..., "kl": ..., "property": ...}).
    n = model.n_nodes
    target_triu = A[:, model.rows, model.cols]
    recon = F.binary_cross_entropy_with_logits(logits, target_triu)

    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()

    P = model.logits_to_probability(logits)
    prop_density = P.sum(dim=(-2, -1)) / (n * (n - 1))
    P3 = P @ P @ P
    prop_triangles = torch.diagonal(P3, dim1=-2, dim2=-1).sum(dim=-1) / (6.0 * n)

    s_rho, s_t = prop_scales
    property = 0.5 * (
        ((prop_density - raw_conditions[:, 0]) / s_rho).pow(2) +
        ((prop_triangles - raw_conditions[:, 1]) / s_t).pow(2)
    ).mean()

    total_loss = recon + beta * kl + property_weight * property
    return (total_loss, {"recon": recon, "kl": kl, "property": property})