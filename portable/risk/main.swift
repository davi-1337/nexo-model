import Foundation

let mode = CommandLine.arguments.dropFirst().first ?? "trained"
while let line=readLine() {
    let input=try JSONDecoder().decode(String.self,from:Data(line.utf8))
    if mode=="risk" {
        let draft=DizfioBase.edit(input).draft
        print(String(decoding:try JSONEncoder().encode(Dizfio.riskFeatures(draft)),as:UTF8.self))
    } else {
        let t=DispatchTime.now().uptimeNanoseconds
        let p=Dizfio.assess(input,policy:mode)
        let ms=Double(DispatchTime.now().uptimeNanoseconds-t)/1e6
        let json=try JSONSerialization.data(withJSONObject:["text":p.draft,"review":p.review,"changed":p.changed,"ms":ms],options:[.sortedKeys])
        print(String(decoding:json,as:UTF8.self))
    }
}
