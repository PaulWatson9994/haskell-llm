module SelfAttentionTest(unitTests) where

import Test.Tasty ( testGroup, TestTree )
import Test.Tasty.HUnit ( testCase, (@?=), assertBool )

import Data.Matrix ( zero, identity, nrows, ncols, toLists, Matrix)

import SelfAttention ( SelfAttentionParams(..), mkSelfAttentionParams, attentionWeights, selfAttention )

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

attentionWeightsP59 :: [Double]
attentionWeightsP59 =  -- [RASCHKA26, p59]
    [0.1455, 0.2278, 0.2278, 0.2249, 0.1285, 0.1077, 0.1656]

attentionWeightsP63 :: Matrix Double
attentionWeightsP63 =  -- [RASCHKA26, p63]
    fromLists [[0.2098, 0.2006, 0.1981, 0.1242, 0.1220, 0.1452],
               [0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581],
               [0.1390, 0.2369, 0.2326, 0.1242, 0.1108, 0.1565],
               [0.1435, 0.2074, 0.2046, 0.1462, 0.1263, 0.1720],
               [0.1526, 0.1958, 0.1975, 0.1367, 0.1879, 0.1295],
               [0.1385, 0.2184, 0.2128, 0.1420, 0.0988, 0.1896]]

-- Input embedding size (d_in) and output embedding size (d_out) [RASCHKA26, p65]
dIn, dOut :: Int
dIn = 3
dOut = 2

-- Fixed weights: with a zero query matrix every attention score is 0, so the
-- weights are uniform (1/6). With an identity value matrix the values are the
-- inputs themselves, so every context vector is the mean of the inputs.
uniformParams :: SelfAttentionParams
uniformParams = SelfAttentionParams
    { wQuery = zero dIn dIn
    , wKey   = identity dIn
    , wValue = identity dIn
    }

-- Column means of inputsP57
meanOfInputsP57 :: Embedding
meanOfInputsP57 = [2.59 / 6, 3.5 / 6, 3.17 / 6]

unitTests :: TestTree
unitTests = testGroup "Self Attention tests"
  [ testCase "Attention Weights Shape Test" $ do
        params <- mkSelfAttentionParams dIn dOut
        let weights = attentionWeights params inputsP57
        (nrows weights, ncols weights) @?= (6, 6)

  , testCase "Attention Weights Rows Sum To 1 Test" $ do
        params <- mkSelfAttentionParams dIn dOut
        let rowSums = map sum (toLists (attentionWeights params inputsP57))
        assertBool ("Row sums not 1: " ++ show rowSums) $
            all (\s -> abs (s - 1) <= 1e-6) rowSums

  , testCase "Attention Weights In [0,1] Test" $ do
        params <- mkSelfAttentionParams dIn dOut
        let ws = concat (toLists (attentionWeights params inputsP57))
        assertBool ("Weights out of range: " ++ show ws) $
            all (\w -> w >= 0 && w <= 1) ws

  , testCase "Context Vectors Shape Test" $ do
        params <- mkSelfAttentionParams dIn dOut
        let context = selfAttention params inputsP57
        (nrows context, ncols context) @?= (6, dOut)

  , testCase "Uniform Attention Weights Test" $
        assertBool "All weights 1/6" $
            all (\w -> abs (w - 1 / 6) <= 1e-9)
                (concat (toLists (attentionWeights uniformParams inputsP57)))

  , testCase "Uniform Attention Context Vectors Test" $
        assertBool "Every context vector is the mean of the inputs" $
            all (approxEqualLists 1e-9 meanOfInputsP57)
                (toLists (selfAttention uniformParams inputsP57))

  , testCase "Attention Weights P63 Test" $  -- use basic self attention with fixed weights to reproduce the attention weights in [RASCHKA26, p63] or skip to trainable weights
        assertBool "Attention weights match RASCHKA26 p63" $
            all (\(expt, act) -> abs (expt - act) <= 1e-4)
                (zip (concat (toLists attentionWeightsP63)) (concat (toLists (attentionWeights uniformParams inputsP57))))
  ]

approxEqualLists :: Double -> [Double] -> [Double] -> Bool
approxEqualLists tolerance expected actual =
    length expected == length actual &&
    all (\(expt, act) -> abs (expt - act) <= tolerance) (zip expected actual)
