module SelfAttention
    ( SelfAttentionParams(..)
    , mkSelfAttentionParams
    , attentionWeights
    , selfAttention
    ) where

import Data.Matrix(fromLists, fromList, toLists, ncols, transpose, Matrix, multStd, scaleMatrix)
import System.Random (randomRIO)
import Control.Monad (replicateM)
import Data.List (foldl')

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

-- Implement the Self Attention algorithms described on p64-71 of [RAS25]

-- The trainable weight matrices for self-attention [RAS25 p66].
-- Each has shape (input embedding size x output embedding size).
-- They are created once and shared by every call, so that the queries, keys and
-- values are always computed with the same weights.
data SelfAttentionParams = SelfAttentionParams
    { wQuery :: Matrix Double
    , wKey   :: Matrix Double
    , wValue :: Matrix Double
    }

mkSelfAttentionParams:: Int -> Int -> IO SelfAttentionParams
-- Randomly initialise the query, key and value weight matrices.
-- Parameters:
--   inputEmbeddingSize: Size of the input embeddings.
--   outputEmbeddingSize: Size of the output embeddings.
-- Returns:
--   the self-attention parameters.
mkSelfAttentionParams inputEmbeddingSize outputEmbeddingSize =
    do
        q <- mkRandomMatrix inputEmbeddingSize outputEmbeddingSize
        k <- mkRandomMatrix inputEmbeddingSize outputEmbeddingSize
        v <- mkRandomMatrix inputEmbeddingSize outputEmbeddingSize
        return $ SelfAttentionParams { wQuery = q, wKey = k, wValue = v }

attentionScores:: SelfAttentionParams -> [Embedding] -> Matrix Double
attentionScores params embeddings =
        let queries = mkQueries params embeddings
            keys = mkKeys params embeddings
        in multStd queries (transpose keys)

scaleAttentionWeights:: Matrix Double -> Matrix Double -> Matrix Double
-- Scale the scores by 1/sqrt(key dimension) and apply softmax to each row.
scaleAttentionWeights scores keys =
    softmaxRows $ scaleMatrix (1 / sqrt (fromIntegral (ncols keys))) scores

attentionWeights:: SelfAttentionParams -> [Embedding] -> Matrix Double
attentionWeights params embeddings =
    let
        keys = mkKeys params embeddings
        scores = attentionScores params embeddings
    in scaleAttentionWeights scores keys

contextVectors:: Matrix Double -> Matrix Double -> Matrix Double
contextVectors weights values = multStd weights values

selfAttention:: SelfAttentionParams -> [Embedding] -> Matrix Double
-- [RAS25 p71]
-- Compute the context vectors for a sequence of input embeddings.
selfAttention params embeddings =
    contextVectors (attentionWeights params embeddings) (mkValues params embeddings)

mkKeys:: SelfAttentionParams -> [Embedding] -> Matrix Double
-- [RAS25 p66]
-- Create the key matrix: the input embeddings matrix multiplied by the key weight matrix.
mkKeys params = mkProjection (wKey params)

mkValues:: SelfAttentionParams -> [Embedding] -> Matrix Double
-- [RAS25 p66]
-- Create the value matrix: the input embeddings matrix multiplied by the value weight matrix.
mkValues params = mkProjection (wValue params)

mkQueries:: SelfAttentionParams -> [Embedding] -> Matrix Double
-- [RAS25 p66]
-- Create the query matrix: the input embeddings matrix multiplied by the query weight matrix.
mkQueries params = mkProjection (wQuery params)

mkProjection:: Matrix Double -> [Embedding] -> Matrix Double
-- [RAS25 p70]
-- Project a sequence of input embeddings with a weight matrix.
-- Parameters:
--   weights: Weight matrix (input embedding size x output embedding size).
--   embeddings: List of input embeddings.
-- Returns:
--   the projection matrix (number of embeddings x output embedding size).
mkProjection weights embeddings = multStd (mkEmbeddingsMatrix embeddings) weights

mkEmbeddingsMatrix:: [Embedding] -> Matrix Double
mkEmbeddingsMatrix embeddings = fromLists embeddings

mkRandomMatrix:: Int -> Int -> IO (Matrix Double)
-- A rows x cols matrix with values drawn uniformly from [-0.1, 0.1].
mkRandomMatrix rows cols =
    do
        values <- replicateM (rows * cols) (randomRIO (-0.1, 0.1))
        return $ fromList rows cols values

softmaxRows :: Matrix Double -> Matrix Double
-- apply softmax to each row of a matrix
-- Parameters:
--   m: Input matrix.
-- Returns:
--   Matrix with softmax applied to each row.
softmaxRows m =
    let rows = toLists m
        smRows = Prelude.map softmax rows
    in fromLists smRows

-- Numerically stable softmax for a list of Doubles
softmax :: [Double] -> [Double]
softmax xs =
    let maxX = Prelude.maximum xs
        exps = Prelude.map (\x -> exp (x - maxX)) xs  -- subtract max for stability
        sumExps = foldl' (+) 0 exps
    in Prelude.map (/ sumExps) exps
