# Message architecture

Five layers and four heads in the frozen backbone. The CGCNN atom input and RBF distance embedding come from the existing Matformer pipeline. Projected RBF edges enter both the original attention interaction and value message. For one head and one edge, U = Linear384→384([V_i,V_j,E′]), A = sigmoid(LayerNorm384(dropout([Q_i,Q_i,Q_i] ⊙ [K_i,K_j,E′] / sqrt(384)))). The actual base message is LayerNorm128(Linear384→128(U ⊙ A)). This uses an elementwise sigmoid. The history uses dropout zero at this call site.

DR adds the frozen edge-condition MLP output with shape [E,4,128] after that normalization and before neighbor summation. The existing geometry embedding and endpoint features are branch inputs. Zero initialization of the final projection preserves the shared initial network function.

Active-MLP replaces only the message updater with Linear(384,k), SiLU, Linear(k,384). The frozen k values are [230,230,230,230,229]. It has 61 more parameters than DR-Physical. It retains the original attention and backbone geometry.

DR-All extends the residual mask beyond origin1 to valid nonzero-displacement periodic self-images in origins 2 and 3. The model, residual features, aggregation position, and graph rows are unchanged. No synthetic zero displacement self-edge is activated by the extension.

The direct-attention modulation study was discontinued and not evaluated.
