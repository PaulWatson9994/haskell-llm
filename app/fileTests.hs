module FileTests(fileTests) where

import Test.Tasty ( withResource, testGroup, TestTree )
import Test.Tasty.HUnit ( testCase, (@?=), assertFailure )

import Control.Exception (try, IOException)

import Tokenise (tokenise, tokenToIdMapper, textToIds)

import InputTargetPairs (generateInputTargetPairs)

import qualified Data.Text as T
import qualified Data.Text.IO as TIO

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

-- Safely load a file as Text
loadFile :: FilePath -> IO (Either IOException T.Text)
loadFile path = try (TIO.readFile path)

bookFileLocation :: FilePath
bookFileLocation = "C:/git/haskell-llm/data/TheVerdict.txt"

fileTests :: TestTree
fileTests =
    withResource (loadFile bookFileLocation)           -- acquire
               (\_ -> pure ())                       -- release (none needed)
               mkFileTests

mkFileTests :: IO (Either IOException T.Text) -> TestTree
mkFileTests getFileContent =
    testGroup "File tests"
  [ testCase "File can be read" $ do
        result <- getFileContent
        case result of
          Left err   -> assertFailure ("Failed to read file: " ++ show err)
          Right text -> text @?= text,  -- simple check that file exists,
   testCase "Check Tokenisation" $ do
         result <- getFileContent
         case result of
            Left err   -> assertFailure ("Failed to read file: " ++ show err)
            Right text ->
                    length (inputPairs (T.unpack text)) `compare` 500 @?= LT
  ]

inputPairs :: String -> [([Int], Int)]
inputPairs content = let tokenMapper = tokenToIdMapper (tokenise content) in
   generateInputTargetPairs 5 (take 500 (textToIds content tokenMapper))
