module CausalAttentionTest(unitTests) where

import Test.Tasty ( testGroup, TestTree )
import Test.Tasty.HUnit ( testCase, (@?=), assertBool )

import Data.Matrix ( zero, identity, nrows, ncols, toLists )

import SelfAttention ( SelfAttentionParams(..), mkSelfAttentionParams )
import CausalAttention ( causalAttentionScores )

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

-- https://hackage.haskell.org/package/tasty

inputsP57 :: [Embedding]
inputsP57 =  -- [RASCHKA26, p57]
    [[0.43, 0.15, 0.89], -- Your     (x^1)
     [0.55, 0.87, 0.66], -- journey  (x^2)
     [0.57, 0.85, 0.64], -- starts   (x^3)
     [0.22, 0.58, 0.33], -- with     (x^4)
     [0.77, 0.25, 0.10], -- one      (x^5)
     [0.05, 0.80, 0.55]] -- step     (x^6)

-- Input embedding size (d_in) and output embedding size (d_out) [RASCHKA26, p65]
dIn, dOut :: Int
dIn = 3
dOut = 2

-- Fixed weights: with a zero query matrix every self-attention weight is the
-- same, so after masking and renormalising, row i is 1/i for the first i
-- entries and 0 for the rest.
uniformParams :: SelfAttentionParams
uniformParams = SelfAttentionParams
    { wQuery = zero dIn dIn
    , wKey   = identity dIn
    , wValue = identity dIn
    }

expectedUniformCausal :: [[Double]]
expectedUniformCausal =
    [ [ if j <= i then 1 / fromIntegral i else 0 | j <- [1 .. n] ] | i <- [1 .. n] ]
  where n = length inputsP57 :: Int

-- Entries above the diagonal
aboveDiagonal :: [[Double]] -> [Double]
aboveDiagonal rows = [ w | (i, row) <- zip [0 :: Int ..] rows, (j, w) <- zip [0 ..] row, j > i ]

unitTests :: TestTree
unitTests = testGroup "Causal Attention tests"
  [ testCase "Causal Attention Shape Test" $ do
        params <- mkSelfAttentionParams dIn dOut
        let weights = causalAttentionScores params inputsP57
        (nrows weights, ncols weights) @?= (6, 6)

  , testCase "Causal Attention Rows Sum To 1 Test" $ do
        params <- mkSelfAttentionParams dIn dOut
        let rowSums = map sum (toLists (causalAttentionScores params inputsP57))
        assertBool ("Row sums not 1: " ++ show rowSums) $
            all (\s -> abs (s - 1) <= 1e-6) rowSums

  , testCase "Causal Attention Masks Future Tokens Test" $ do
        params <- mkSelfAttentionParams dIn dOut
        let above = aboveDiagonal (toLists (causalAttentionScores params inputsP57))
        assertBool ("Non-zero weights above diagonal: " ++ show above) $
            all (== 0) above

  , testCase "Causal Attention First Token Attends Only To Itself Test" $ do
        params <- mkSelfAttentionParams dIn dOut
        let firstRow = head (toLists (causalAttentionScores params inputsP57))
        assertBool ("First row: " ++ show firstRow) $
            abs (head firstRow - 1) <= 1e-9 && all (== 0) (tail firstRow)

  , testCase "Uniform Causal Attention Test" $
        assertBool "Row i is 1/i for the first i entries, 0 after" $
            and (zipWith (approxEqualLists 1e-9)
                         expectedUniformCausal
                         (toLists (causalAttentionScores uniformParams inputsP57)))
  ]

approxEqualLists :: Double -> [Double] -> [Double] -> Bool
approxEqualLists tolerance expected actual =
    length expected == length actual &&
    all (\(expt, act) -> abs (expt - act) <= tolerance) (zip expected actual)
