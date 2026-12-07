module SelfAttention(attentionWeights2) where

import Data.Matrix
import System.Random (randomRIO)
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

attentionScores:: [Embedding] -> Int -> Matrix Double
attentionScores embeddings outputEmbeddingSize = 
        -- embeddingsMatrix = fromLists embeddings
        let queries = mkQueries embeddings outputEmbeddingSize
            keys = mkKeys embeddings outputEmbeddingSize
        in queries * transpose keys

attentionWeights:: Matrix Double -> Matrix Double -> Matrix Double
attentionWeights attentionScores keys = softmaxRows $ attentionScores / (sqrt $ fromIntegral (ncols keys))

attentionWeights2:: [Embedding] -> Int -> Matrix Double
attentionWeights2 embeddings outputEmbeddingSize = 
    let
        keys = mkKeys embeddings outputEmbeddingSize
        scores = attentionScores embeddings outputEmbeddingSize
    in softmaxRows $ scores / (sqrt $ fromIntegral (ncols keys))

contextVectors:: Matrix Double -> Matrix Double -> Matrix Double
contextVectors attentionWeights values = attentionWeights * values

mkKeys:: [Embedding] -> Int -> Matrix Double
-- [RAS25 p70]
-- Create the key matrix for self-attention given a sequence of input embeddings and the output embedding size.
-- The key matrix is computed as the product of the input embeddings matrix and a randomly initialized weight matrix.
-- The weight matrix is randomly initialized with values between -0.1 and 0.1.
-- Parameters:
--   embeddings: List of input embeddings.
--   outputEmbeddingSize: Size of the output embeddings.
-- Returns:
--   the key matrix.
mkKeys = mkProjection

mkValues:: [Embedding] -> Int -> Matrix Double
-- [RAS25 p70]
-- Create the value matrix for self-attention given a sequence of input embeddings and the output embedding size.
-- The value matrix is computed as the product of the input embeddings matrix and a randomly initialized weight matrix.
-- The weight matrix is randomly initialized with values between -0.1 and 0.1.
-- Parameters:
--   embeddings: List of input embeddings.
--   outputEmbeddingSize: Size of the output embeddings.
-- Returns:
--   the value matrix.
mkValues = mkProjection

mkQueries:: [Embedding] -> Int -> Matrix Double
-- [RAS25 p70]
-- Create the query matrix for self-attention given a sequence of input embeddings and the output embedding size.
-- The query matrix is computed as the product of the input embeddings matrix and a randomly initialized weight matrix.
-- The weight matrix is randomly initialized with values between -0.1 and 0.1.
-- Parameters:
--   embeddings: List of input embeddings.
--   outputEmbeddingSize: Size of the output embeddings.
-- Returns:
--   the query matrix.
mkQueries = mkProjection

mkProjection:: [Embedding] -> Int -> Matrix Double
-- [RAS25 p70]
-- Create the projection matrix for self-attention given a sequence of input embeddings and the output embedding size.
-- The projection matrix is computed as the product of the input embeddings matrix and a randomly initialized weight matrix.
-- The weight matrix is randomly initialized with values between -0.1 and 0.1.
-- Parameters:
--   embeddings: List of input embeddings.
--   outputEmbeddingSize: Size of the output embeddings.
-- Returns:
--   the projection matrix.
mkProjection embeddings outputEmbeddingSize = 
    let embeddingsMatrix = fromLists embeddings
        inputEmbeddingSize = ncols embeddingsMatrix
        weights = mkRandomMatrix inputEmbeddingSize outputEmbeddingSize
        in embeddingsMatrix * weights

mkRandomMatrix:: Int -> Int -> Matrix Double
mkRandomMatrix rows cols = 
    matrix rows cols (\_ -> randomRIO (-0.1, 0.1))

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
