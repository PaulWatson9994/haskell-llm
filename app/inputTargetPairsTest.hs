module InputTargetPairsTest(unitTests) where

import Test.Tasty ( testGroup, TestTree )
import Test.Tasty.HUnit ( testCase, (@?=), assertBool )

import InputTargetPairs ( generateInputTargetPairs )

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

tokenIds :: [Int]
tokenIds = [10 .. 29]   -- 20 token ids

contextLength :: Int
contextLength = 4

pairs :: [([Int], Int)]
pairs = generateInputTargetPairs contextLength tokenIds

unitTests :: TestTree
unitTests = testGroup "Input Target Pairs tests"
  [ testCase "Small Example Test" $
        generateInputTargetPairs 2 [1 .. 6]
            @?= [([1, 2], 3), ([2, 3], 4), ([3, 4], 5), ([4, 5], 6)]

  , testCase "Number Of Pairs Test" $
        length pairs @?= length tokenIds - contextLength

  , testCase "Inputs Have Context Length Test" $
        assertBool "Every input has contextLength tokens" $
            all ((== contextLength) . length . fst) pairs

  , testCase "Target Is The Next Token Test" $
        assertBool "Pair i is (tokens i .. i+ctx-1, token i+ctx)" $
            and [ input == take contextLength (drop i tokenIds)
                  && target == tokenIds !! (i + contextLength)
                | (i, (input, target)) <- zip [0 ..] pairs ]

  , testCase "Exactly Context Length Plus One Tokens Test" $
        generateInputTargetPairs 4 [290, 4920, 2241, 287, 257]
            @?= [([290, 4920, 2241, 287], 257)]

  , testCase "Too Few Tokens Gives No Pairs Test" $
        generateInputTargetPairs 4 [1, 2, 3, 4] @?= []

  , testCase "Empty Input Gives No Pairs Test" $
        generateInputTargetPairs 4 [] @?= []
  ]
