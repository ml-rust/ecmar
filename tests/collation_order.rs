//! CLDR/ICU collation ordering tests for `String.prototype.localeCompare` and
//! `Intl.Collator`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

fn eval(src: &str) -> String {
    let mut realm = Realm::with_config(VmConfig::default()).expect("realm");
    let val = realm.eval(src).expect("eval");
    realm.format_value(val)
}

#[test]
fn root_collation_punctuation_digits_letters() {
    let out = eval(
        r#"
        const samples = [' ', '_', '-', ',', ';', ':', '!', '?', '.', "'", '"', '(', ')', '[', ']', '{', '}', '@', '*', '/', '\\', '&', '#', '%', '`', '^', '+', '<', '=', '>', '|', '~', '$', '0', '9', '10', 'a', 'A', 'ä', 'Ä', 'b', 'B', 'z', 'Z'];
        const sorted = samples.slice().sort((a, b) => a.localeCompare(b));
        const okPunctBeforeDigits = sorted.indexOf('~') < sorted.indexOf('0')
            && sorted.indexOf('$') < sorted.indexOf('0')
            && sorted.indexOf(' ') < sorted.indexOf('_')
            && sorted.indexOf('_') < sorted.indexOf('-')
            && sorted.indexOf('-') < sorted.indexOf(',')
            && sorted.indexOf('(') < sorted.indexOf('[');
        const okDigitsBeforeLetters = sorted.indexOf('9') < sorted.indexOf('a')
            && sorted.indexOf('10') < sorted.indexOf('9');
        const okLetters = sorted.indexOf('a') < sorted.indexOf('A')
            && sorted.indexOf('A') < sorted.indexOf('ä')
            && sorted.indexOf('ä') < sorted.indexOf('Ä')
            && sorted.indexOf('Ä') < sorted.indexOf('b')
            && sorted.indexOf('b') < sorted.indexOf('B')
            && sorted.indexOf('z') < sorted.indexOf('Z');
        JSON.stringify({ okPunctBeforeDigits, okDigitsBeforeLetters, okLetters });
        "#,
    );
    assert_eq!(
        out,
        r#"{"okPunctBeforeDigits":true,"okDigitsBeforeLetters":true,"okLetters":true}"#
    );
}

#[test]
fn root_collation_expansions_ignorables_and_scripts() {
    let out = eval(
        r#"
        [
            "".localeCompare("\u00ad") === 0,
            "a\u0301".localeCompare("á") === 0,
            "ab".localeCompare("a\u00adb") === 0,
            "ae".localeCompare("æ") < 0,
            "æ".localeCompare("b") < 0,
            "o".localeCompare("ø") < 0,
            "ø".localeCompare("p") < 0,
            "n".localeCompare("ñ") < 0,
            "ñ".localeCompare("o") < 0,
            "ss".localeCompare("ß") < 0,
            "sS".localeCompare("ß") < 0,
            "ß".localeCompare("t") < 0,
            "a b".localeCompare("a-b") < 0,
            "a_b".localeCompare("a-b") < 0,
            "a-b".localeCompare("a'b") < 0,
            "a'b".localeCompare("ab") < 0,
            "co-op".localeCompare("coop") < 0,
            "и".localeCompare("И") < 0,
            "あ".localeCompare("ア") < 0,
            "Z".localeCompare("и") < 0,
            "И".localeCompare("あ") < 0,
            "ア".localeCompare("中") < 0,
        ].every(Boolean)
        "#,
    );
    assert_eq!(out, "true");
}

#[test]
fn root_locale_compare_matches_default_collator_all_pairs() {
    let out = eval(
        r#"
        const L = [' ','_','-',',',';',':','!','?','.',"'",'"','(',')','[',']','{','}','@','*','/','\\','&','#','%','`','^','+','<','=','>','|','~','$','0','9','10','a','A','ä','Ä','b','B','é','e','E','ß','ss','sS','z','Z','ab','aB','Ab','a b','a-b',"a'b",'a_b','co-op','coop','æ','ae','ø','o','ñ','n','И','и','あ','ア','中','','\u00ad','a\u0301','á'];
        const c = new Intl.Collator();
        let diffs = 0;
        for (let i = 0; i < L.length; i++) {
            for (let j = 0; j < L.length; j++) {
                const a = Math.sign(L[i].localeCompare(L[j]));
                const b = Math.sign(c.compare(L[i], L[j]));
                if (a !== b) diffs++;
            }
        }
        diffs;
        "#,
    );
    assert_eq!(out, "0");
}

#[test]
fn collator_options_sensitivity_numeric_punct_case_first() {
    let out = eval(
        r#"
        const base = new Intl.Collator("und", { sensitivity: "base" });
        const accent = new Intl.Collator("und", { sensitivity: "accent" });
        const cs = new Intl.Collator("und", { sensitivity: "case" });
        const variant = new Intl.Collator("und", { sensitivity: "variant" });
        const num = new Intl.Collator("und", { numeric: true });
        const noPunct = new Intl.Collator("und", { ignorePunctuation: true });
        const upper = new Intl.Collator("und", { caseFirst: "upper" });
        const lower = new Intl.Collator("und", { caseFirst: "lower" });
        [
            base.compare("a", "A") === 0,
            base.compare("a", "á") === 0,
            base.compare("a", "b") < 0,
            accent.compare("a", "A") === 0,
            accent.compare("a", "á") < 0,
            cs.compare("a", "á") === 0,
            cs.compare("a", "A") < 0,
            variant.compare("a", "A") < 0,
            variant.compare("a", "á") < 0,
            num.compare("2", "10") < 0,
            num.compare("a2b", "a10b") < 0,
            noPunct.compare("co-op", "coop") === 0,
            noPunct.compare("di Silva", "diSilva") === 0,
            upper.compare("A", "a") < 0,
            lower.compare("a", "A") < 0,
        ].every(Boolean)
        "#,
    );
    assert_eq!(out, "true");
}

#[test]
fn ascii_fast_path_handles_control_chars() {
    let out = eval(
        r#"
        const c = new Intl.Collator();
        [
            "a".localeCompare("a\u0000") === c.compare("a", "a\u0000"),
            "a\u0000".localeCompare("a") === c.compare("a\u0000", "a"),
            "a\u0000b".localeCompare("ab") === c.compare("a\u0000b", "ab"),
            "".localeCompare("\u0000") === c.compare("", "\u0000"),
            "a".localeCompare("a\u0000") === 0,
        ].every(Boolean)
        "#,
    );
    assert_eq!(out, "true");
}

#[test]
fn locale_specific_collation_rules() {
    let out = eval(
        r#"
        const esTrad = new Intl.Collator("es-u-co-trad", { sensitivity: "base" });
        const en = new Intl.Collator("en", { sensitivity: "base" });
        const dePhone = new Intl.Collator("de-u-co-phonebk", { sensitivity: "base" });
        const frCa = new Intl.Collator("fr-CA", { sensitivity: "accent" });
        [
            // Traditional Spanish treats "ch" as sorting after "c" / before "d", specifically "cz" < "ch"
            esTrad.compare("cz", "ch") < 0,
            en.compare("ch", "cz") < 0,
            // German phonebook sorts "ä" between "ad" and "af" (like "ae")
            dePhone.compare("ad", "ä") < 0,
            dePhone.compare("ä", "af") < 0,
            // Canadian French uses backward secondary weights (rightmost accent wins)
            frCa.compare("cote", "côte") < 0,
            frCa.compare("côte", "coté") < 0,
        ].every(Boolean)
        "#,
    );
    assert_eq!(out, "true");
}

#[test]
fn collator_danish_default_case_first() {
    let out = eval(
        r#"
        [
            new Intl.Collator("da").resolvedOptions().caseFirst === "upper",
            new Intl.Collator("da").compare("A", "a") < 0,
            new Intl.Collator("da", { caseFirst: "lower" }).resolvedOptions().caseFirst === "lower",
            new Intl.Collator("da", { caseFirst: "false" }).resolvedOptions().caseFirst === "false",
            new Intl.Collator("en").resolvedOptions().caseFirst === "false",
            "A".localeCompare("a", "da") < 0,
        ].every(Boolean)
        "#,
    );
    assert_eq!(out, "true");
}

#[test]
fn escape_utf16_surrogates() {
    let out = eval(
        r#"
        [
            escape("\ud83d") === "%uD83D",
            escape("\ud83d\ude00") === "%uD83D%uDE00",
            escape("a\u00e9") === "a%E9",
        ].every(Boolean)
        "#,
    );
    assert_eq!(out, "true");
}
