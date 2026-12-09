module EmbeddingsTest(unitTests) where

import Test.Tasty ( testGroup, TestTree )
import Test.Tasty.HUnit ( testCase, (@?=) )

import Embeddings (initialVocabularyEmbeddings)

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

-- example Matrix from p42
exp42 :: [Embedding]
exp42 = [[ 0.3374, -0.1778, -0.1690],
         [ 0.9178,  1.5810,  1.3010],
         [ 1.2753, -0.2010, -0.1606],
         [-0.4015,  0.9666, -1.1481],
         [-1.1589,  0.3255, -0.6315],
         [-2.8400, -0.7849, -1.4096]]

exp43 :: [Embedding]
exp43 = [[ 1.2753, -0.2010, -0.1606],
         [-0.4015,  0.9666, -1.1481],
         [-2.8400, -0.7849, -1.4096],
         [ 0.9178,  1.5810,  1.3010]]

unitTests :: TestTree
unitTests = testGroup "Embeddings tests"
  [
  -- initialVocabularyEmbeddings vocabSize outputDim seed range
  -- p43
    testCase "Basic Embeddings Initialisation Test: Rows" $
        length (initialVocabularyEmbeddings 6 3 42 (-0.1, 0.1)) @?= 6

    -- initialVocabularyEmbeddings vocabSize outputDim seed range
    -- p43
  , testCase "Basic Embeddings Initialisation Test: Cols" $
        length (head (initialVocabularyEmbeddings 6 3 42 (-0.1, 0.1))) @?= 3

  ]
