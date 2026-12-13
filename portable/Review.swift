// Compiled only with the frozen generator output, under a distinct module name.
import Foundation

enum Dizfio {
    static func riskFeatures(_ draft:String) -> [String] {
        let low=draft.lowercased()
        let sentences=low.components(separatedBy:". ")
        let last=sentences.last ?? ""
        let earlier=sentences.dropLast().joined(separator:" ")
        let tail=DizfioBase.matches(#"[\p{L}\d]+"#,last).map { $0[0] }
        let tokens=DizfioBase.matches(#"[\p{L}\d]+"#,earlier).map { $0[0] }
        let earlierNumbers=DizfioBase.matches(#"\d+"#,earlier).count
        let cue = !DizfioBase.matches(#"\b(change|correct|correction|corrigindo|troca|muda|ajusta|digo|desculpa|make|meant|retificando|actually|instead|aliás|wait|rather|melhor|quis dizer|era|was|na verdade|sorry|no|não)\b"#,last).isEmpty
        let drop = !DizfioBase.matches(#"\b(é|era|seria|isso|esse|essa|aquilo|it|its|that|this|those|one|ele|ela)\b"#,last).isEmpty
        let joint = !DizfioBase.matches(#"\b(and|or|e|ou|mas|but)\b"#,earlier).isEmpty
        let numeric = !DizfioBase.matches(#"\d+"#,last).isEmpty
        let short=tail.count<=6
        let anchors=Set(tokens.filter { $0.count>=4 }).intersection(tail)
        let repeated = !DizfioBase.matches(#"\b([\p{L}]{2,})\b, +\1\b"#,low).isEmpty
        let flags:[String:Bool]=["multi":sentences.count>1, "many":sentences.count>2,
          "cue":cue, "pronoun":drop, "joint":joint, "short":short, "number":numeric,
          "prior":earlierNumbers>0,"manyDigits":earlierNumbers>1, "anchor":!anchors.isEmpty,
          "question":last.contains("?"),"repeat":repeated,"bareValue":tail.count<=2 && numeric,
          "noOwner":short && anchors.isEmpty && !earlier.isEmpty,
          "orphan":(cue || drop) && short && !earlier.isEmpty && anchors.isEmpty,
          "competing":joint && anchors.isEmpty && (drop || cue || numeric),
          "unresolved":(numeric && earlierNumbers>1 && anchors.isEmpty),
          "singleCue":sentences.count==1 && cue]
        return ["bias"] + flags.filter { $0.value }.map { $0.key }.sorted()
    }

    static func normalize(_ s:String) -> String {
        // A known boundary rules out the tail of a compound number or decimal.
        let pattern = #"(?:^|(?<= ))([\p{L}]+) +(por cento|percent)(?=[.?!]?$)"#
        guard let hit=DizfioBase.matches(pattern,s).first,
              let range=s.range(of:hit[0],options:.backwards),
              !s.contains("“"), !s.contains("\""),!s.contains("`") else { return s }
        let before=s[..<range.lowerBound].lowercased().split(separator:" ").last.map(String.init) ?? ""
        let pt=["zero","um","dois","três","quatro","cinco","seis","sete","oito","nove","dez","onze","doze","treze","quatorze","quinze","dezesseis","dezessete","dezoito","dezenove"]
        let en=["zero","one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen"]
        let isPT=hit[2].lowercased()=="por cento"
        let allowed=isPT ? ["de","em","para","pra","foi","é","só","cerca","até","caiu","subiu","aumentou","avançamos"] : ["of","at","to","was","is","only","about","up","down","by","roughly","around"]
        guard allowed.contains(before),let i=(isPT ? pt : en).firstIndex(of:hit[1].lowercased()) else { return s }
        return s.replacingCharacters(in:range,with:String(i)+"%")
    }

    static func assess(_ source:String, policy:String="trained") -> (draft:String, review:Bool, changed:Bool) {
        let base=DizfioBase.infer(source,weights:DizfioParameters.weights,threshold:DizfioParameters.threshold,
                                  policy:policy=="all" ? "all" : "trained")
        guard !base.review else { return (source,true,false) }
        let score=riskFeatures(base.draft).reduce(0.0) { $0+(ReviewParameters.weights[$1] ?? 0.0) }
        if policy=="trained" && score>=0 { return (source,true,false) }
        let draft=normalize(base.draft)
        return (draft,false,draft != source)
    }

    static func edit(_ source:String) -> (draft:String, review:Bool, changed:Bool) {
        assess(source)
    }
}
