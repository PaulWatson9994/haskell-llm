module CausalAttention (causalAttentionScores) where
-- [RAS25 p74]
import Data.Matrix (Matrix, matrix, nrows, elementwise, toLists, fromLists)
import SelfAttention (SelfAttentionParams, attentionWeights)

type Embedding = [Double]


-- Copyright 2026 Newcastle University.
--
-- Licensed under the Apache License, Version 2.0 (the "License");
-- you may not use this file except in compliance with the License.
-- you may obtain a copy of the License at
--
--      http://www.apache.org/licenses/LICENSE-2.0
--
-- Unless required by applicable law or agreed to in writing, software
-- distributed under the License is distributed on an "AS IS" BASIS,
-- WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
-- See the License for the specific language governing permissions and
-- limitations under the License.

-- Implement the Causal Attention algorithms described on p74-82 of [RAS25]


-- Create a lower triangular mask with 1s on the diagonal and below, and 0s above the diagonal
trilMask :: Int -> Matrix Double
trilMask n = matrix n n (\(i, j) -> if i >= j then 1.0 else 0.0)


-- Compute the causal attention scores for a sequence of embeddings.
-- The self-attention weights are masked so that each token only attends to itself
-- and earlier tokens, then each row is renormalised to sum to 1.
causalAttentionScores :: SelfAttentionParams -> [Embedding] -> Matrix Double
causalAttentionScores params embeddings =
    let attentionWeights' = attentionWeights params embeddings
        mask = trilMask (nrows attentionWeights')
        maskedAttentionWeights = elementwise (*) attentionWeights' mask
    in normaliseMatrix maskedAttentionWeights

normaliseMatrix:: Matrix Double -> Matrix Double
-- Normalise a matrix by dividing each element by the sum of the elements in its row
normaliseMatrix m =
    let rows = toLists m
        rowSums = map sum rows
        normalisedRows = [map (/ total) row | (row, total) <- zip rows rowSums]
    in fromLists normalisedRows
