import jpype
import jpype.imports
import os
import pooch
from jpype.types import *


def start_jvm():
    if jpype.isJVMStarted():
        return

    jar_path = os.environ.get("PHONEMIZATION_BELG2P_JAR")
    if jar_path:
        jpype.startJVM(classpath=[jar_path], convertStrings=True)
    else:
        jpype.startJVM(classpath=[
            pooch.retrieve(
                url="https://repo1.maven.org/maven2/io/github/belarus/linguistics.BelG2P/1.1.0/linguistics.BelG2P-1.1.0.jar"),
            pooch.retrieve(
                url="https://repo1.maven.org/maven2/io/github/belarus/linguistics.grammardb.common/1.11.0/linguistics.grammardb.common-1.11.0.jar"),
            pooch.retrieve(
                url="https://repo1.maven.org/maven2/org/carrot2/morfologik-fsa/2.2.0/morfologik-fsa-2.2.0.jar")
        ], convertStrings=True)


class PhonemizationBelG2P:
    def __init__(self):
        start_jvm()
        # from org.alex73.fanetyka.impl import FanetykaText
        self._FanetykaText = jpype.JClass("org.alex73.fanetyka.impl.FanetykaText")

    def convert(self, text: str):
        # from org.alex73.fanetyka.impl import FanetykaText
        ft = self._FanetykaText(text)
        return ft.ipa, [str(rule) for rule in ft.processedRules]
