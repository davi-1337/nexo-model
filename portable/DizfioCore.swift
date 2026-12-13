// Dizfio is an experimental proposal ranker. It never writes into a destination.
import Foundation

enum Dizfio {
    struct Proposal: Codable {
        let draft: String
        let features: [String]
        let conservative: Bool
        let admissible: Bool
    }

    static func matches(_ pattern: String, _ text: String) -> [[String]] {
        guard let exp = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else { return [] }
        return exp.matches(in:text, range:NSRange(text.startIndex..., in:text)).map { hit in
            (0..<hit.numberOfRanges).map { j in Range(hit.range(at:j), in:text).map { String(text[$0]) } ?? "" }
        }
    }

    static func capitalize(_ text: String) -> String {
        guard let c = text.first else { return text }
        return c.uppercased()+text.dropFirst()
    }

    // Generate both desirable and undesirable deletions. Labels are inferred by
    // comparing each complete proposed draft to the paired training reference.
    static func proposals(_ s: String) -> [Proposal] {
        guard !s.isEmpty, s.utf8.count <= 8192, s.rangeOfCharacter(from: .newlines) == nil else { return [] }
        var out = [Proposal]()
        let low = s.lowercased()
        let quoted = !matches(#"[“”"«»`]"#, s).isEmpty
        let frozen = quoted || low.contains("://") || s.contains("@")
        func add(_ draft: String, _ kind: String, _ cue: String, _ allow: Bool, _ rule: Bool, _ extras: [String] = []) {
            guard !draft.isEmpty, draft != s else { return }
            let features = ["bias", "op="+kind, "cue="+cue.lowercased(), "opcue="+kind+"|"+cue.lowercased(),
                            "quoted="+String(quoted), "question="+String(s.last=="?")] + extras
            out.append(Proposal(draft:draft, features:features, conservative:rule,
                                admissible:allow && !frozen))
        }
        let fillers = ["um","umm","uh","uhh","ahn","ahm","hum","hã","é","tipo","like","erm","eh"]
        if let hit = matches(#"^([\p{L}']{1,16}), +(.+)$"#, s).first {
            let cue=hit[1].lowercased(), rest=hit[2]
            let isFiller = fillers.contains(cue)
            let strong = ["umm","uh","uhh","ahn","ahm","hã","erm"].contains(cue)
            let uncertain = !matches(#"^(?:dois|duas|três|não e|two|three)\b"#,rest).isEmpty
            let eligible = !uncertain && (strong || (["é","um"].contains(cue) && rest.first?.isUppercase == true))
            add(rest, "opening", cue, eligible, strong, ["filler="+String(isFiller),"capital="+String(rest.first?.isUppercase == true)])
        }
        for hit in matches(#", +([\p{L}']{1,16}), +"#, s) {
            let cue=hit[1].lowercased()
            let allow = ["um","umm","uh","uhh","ahn","ahm","hã","erm"].contains(cue)
            add(s.replacingOccurrences(of:hit[0],with:" "), "middle", cue, allow, allow,
                ["filler="+String(fillers.contains(cue))])
        }
        if let hit=matches(#"^([\p{L}']+) +([\p{L}']+), +([\p{L}']+) +(.+)$"#,s).first {
            let common=hit[1].lowercased()==hit[3].lowercased()
            let articles = ["a","o","the"]
            let parallel = articles.contains(hit[1].lowercased()) && articles.contains(hit[3].lowercased())
            if parallel {
                let phrase = hit[4].lowercased().split(separator:" ").map(String.init)
                let second = phrase.dropFirst().first ?? ""
                let list = ["e","and","or","ou","are","were","have","são","estão","ficaram"].contains(second) || hit[4].contains(",")
                let singular = second.hasSuffix("ou") || second.hasSuffix("iu") || second.hasSuffix("e") || ["foi","é","is","was","has"].contains(second)
                if !list && singular {
                    add(capitalize(hit[3]+" "+hit[4]),"restart",hit[1],true,false,
                        ["parallel=true","singular=true","common="+String(common)])
                }
            }
            let pronoun=["eu","vou","i","i'll","we","she","he","ela","ele","nós"].contains(hit[1].lowercased())
            let exact=hit[4].lowercased().hasPrefix(hit[2].lowercased()+" ")
            let protectedWord = ["never","not","não","nunca","talvez","might","could","may","must","should","only","só"]
            add(capitalize(hit[3]+" "+hit[4]), "restart", hit[1],
                common && pronoun && exact && !protectedWord.contains(hit[2].lowercased()), common && pronoun && exact,
                ["common="+String(common),"exact="+String(exact),"pronoun="+String(pronoun)])
        }
        let cuePattern = #"(?:quer dizer|digo|corrigindo|melhor|aliás|sorry|i mean|actually|rather|correction|wait)"#
        let value = #"(?:(?:R?\$ *)?\d+(?:[.,]\d+)?%?|[\p{L}]{1,25})"#
        let repairs = matches(#"(?<!\S)("#+value+#"), +("#+cuePattern+#"), +("#+value+#")(?=\s|[.?!]?$)"#,s)
        if !repairs.isEmpty {
            var revised=s, valid=true, numeric=true
            for hit in repairs {
                let old=hit[1], new=hit[3]
                let shape = { (x:String) in x.replacingOccurrences(of:#"\d+(?:[.,]\d+)?"#,with:"#",options:.regularExpression) }
                let count = matches(#"\d"#,old).count
                let letter = old.count==1 && new.count==1 && old.first?.isUppercase==true && new.first?.isUppercase==true
                let color = ["azul","verde","vermelho","amarelo","preto","branco","green","blue","red","yellow","black","white"]
                let peer = color.contains(old.lowercased()) && color.contains(new.lowercased())
                if count==0 { numeric=false }
                if !(letter || peer || (count>0 && shape(old)==shape(new))) { valid=false }
                guard let range=revised.range(of:hit[0]) else { valid=false; break }
                revised.replaceSubrange(range, with:new)
            }
            add(revised,"repair",repairs[0][2],valid,numeric && valid,
                ["typed="+String(valid),"numeric="+String(numeric),"many="+String(repairs.count>1),"operation="+String(valid && numeric)])
        }
        let clauses=s.components(separatedBy:". ")
        if clauses.count==2, let h=matches(#"^(antes disso|before that|first|primeiro), +(.+)[.]$"#,clauses[1]).first {
            let safe = !clauses[0].contains(",") && !clauses[0].contains("?") && matches(#"\b(if|se|unless|maybe|talvez|might|could|depois|after)\b"#,low).isEmpty
            if safe { add(capitalize(h[2])+". "+clauses[0]+".","order",h[1],true,true) }
        }
        if clauses.count>=2, let h=matches(#"^(corrigindo|retificando|correction), +(.+)\.$"#,clauses.last!).first {
            let words=h[2].split(separator:" ").map(String.init)
            var options=[String]()
            if words.count>=3 {
                for (i,c) in clauses.dropLast().enumerated() {
                    let previous=c.split(separator:" ").map(String.init)
                    guard previous.count>=words.count else { continue }
                    let start=previous.count-words.count
                    let diff=words.indices.filter { words[$0].lowercased() != previous[start+$0].lowercased() }
                    if diff.count==1, let j=diff.first, j>=2 {
                        let old=previous[start+j], new=words[j]
                        let nums=matches(#"^\d+$"#,old).count==1 && matches(#"^\d+$"#,new).count==1
                        let months=Set("janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro january february march april may june july august september october november december".split(separator:" ").map(String.init))
                        guard nums || (months.contains(old.lowercased()) && months.contains(new.lowercased())) else { continue }
                        var edited=previous
                        edited[start+j]=new
                        var copy=Array(clauses.dropLast())
                        copy[i]=edited.joined(separator:" ")
                        options.append(copy.joined(separator:". ")+".")
                    }
                }
            }
            if options.count==1 { add(options[0],"late",h[1],true,true) }
        }
        return out
    }

    static func infer(_ source:String, weights:[String:Double], threshold:Double,
                      policy:String="trained") -> (draft:String,review:Bool,changed:Bool) {
        guard source.utf8.count<=8192 else { return (source,true,false) }
        var draft=source
        for _ in 0..<4 {
            let edits=proposals(draft).filter { $0.admissible }
            let ranked=edits.map { edit -> (Proposal,Double) in
                let score=edit.features.reduce(0.0) { $0+(weights[$1] ?? 0) }
                return (edit,score)
            }
            let chosen:Proposal?
            switch policy {
            case "rules": chosen=edits.first { $0.conservative }
            case "all": chosen=edits.first
            default: chosen=ranked.filter { $0.1>=threshold }.max { $0.1<$1.1 }?.0
            }
            guard let next=chosen else { break }
            draft=next.draft
        }
        let unresolved = !matches(#"\b(corrige pra|corrigindo|retificando|correction|change it to|actually|quer dizer|i mean|sorry|digo)\b"#,draft).isEmpty
        let uncertainNumber = !matches(#"\d, +[\p{L} ]{1,16}, +\d"#,draft).isEmpty
        return unresolved || uncertainNumber ? (source,true,false) : (draft,false,draft != source)
    }

    static func edit(_ source:String) -> (draft:String,review:Bool,changed:Bool) {
        infer(source,weights:DizfioParameters.weights,threshold:DizfioParameters.threshold)
    }
}
