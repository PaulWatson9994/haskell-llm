module TokeniseTest(unitTests) where

import Test.Tasty ( testGroup, TestTree )
import Test.Tasty.HUnit ( testCase, (@?=), assertBool )

import qualified Data.Map as Map
import Data.List ( nub )

import Tokenise ( tokenise, tokenToIdMapper, idToTokenMapper, textToIds )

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

-- Opening of "The Verdict" [RASCHKA26, p22]
sampleText :: String
sampleText = "I HAD always thought Jack Gisburn rather a cheap genius--though a good fellow enough--so it was no great surprise to me to hear that, in the height of his glory, he had dropped his painting, married a rich widow, and established himself in a villa on the Riviera."

sampleMapper :: Map.Map String Int
sampleMapper = tokenToIdMapper (tokenise sampleText)

unitTests :: TestTree
unitTests = testGroup "Tokenise tests"
  [ testCase "Tokenise Words And Punctuation Test" $
        tokenise "Hello, world." @?= ["Hello", ",", "world", ".", "<endoftext>"]

  , testCase "Tokenise Ignores Whitespace Test" $
        tokenise "  a \n b\t" @?= ["a", "b", "<endoftext>"]

  , testCase "Tokenise Double Dash As One Token Test" $
        tokenise "genius--though" @?= ["genius", "--", "though", "<endoftext>"]

  , testCase "Tokenise Single Dash Test" $
        tokenise "well-known" @?= ["well", "-", "known", "<endoftext>"]

  , testCase "Tokenise Apostrophe Test" $
        tokenise "it's" @?= ["it", "'", "s", "<endoftext>"]

  , testCase "Tokenise Empty String Test" $
        tokenise "" @?= ["<endoftext>"]

  , testCase "Token Ids Are Unique Test" $
        let ids = Map.elems sampleMapper
        in length (nub ids) @?= length ids

  , testCase "Token Ids Are Contiguous Test" $
        Map.keys (idToTokenMapper sampleMapper) @?= [0 .. Map.size sampleMapper - 1]

  , testCase "Special Tokens Have The Last Ids Test" $
        (sampleMapper Map.! "<unk>", sampleMapper Map.! "<endoftext>")
            @?= (Map.size sampleMapper - 2, Map.size sampleMapper - 1)

  , testCase "Mapper Contains Special Tokens Test" $
        assertBool "<unk> and <endoftext> in vocabulary" $
            Map.member "<unk>" sampleMapper && Map.member "<endoftext>" sampleMapper

  , testCase "Token Ids Follow Sorted Order Test" $
        assertBool "\"I\" < \"Jack\" < \"cheap\"" $
            sampleMapper Map.! "I" < sampleMapper Map.! "Jack"
            && sampleMapper Map.! "Jack" < sampleMapper Map.! "cheap"

  , testCase "Id To Token Mapper Inverts Token To Id Mapper Test" $
        let inverse = idToTokenMapper sampleMapper
        in assertBool "Every token maps back to itself" $
            all (\(token, tokenId) -> inverse Map.! tokenId == token) (Map.toList sampleMapper)

  , testCase "Text To Ids Round Trip Test" $
        let inverse = idToTokenMapper sampleMapper
        in map (inverse Map.!) (textToIds sampleText sampleMapper) @?= tokenise sampleText

  , testCase "Unknown Word Maps To <unk> Test" $
        textToIds "zebra" sampleMapper @?= [sampleMapper Map.! "<unk>", sampleMapper Map.! "<endoftext>"]
  ]
