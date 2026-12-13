import Foundation

// Each input line is a JSON string. No model gets access to reference text.
let action=CommandLine.arguments.dropFirst().first ?? "trained"
let encoder=JSONEncoder()
encoder.outputFormatting = [.sortedKeys]
while let line=readLine() {
    let source=try JSONDecoder().decode(String.self, from:Data(line.utf8))
    if action=="proposals" {
        print(String(decoding:try encoder.encode(Dizfio.proposals(source)),as:UTF8.self))
    } else {
        let t=DispatchTime.now().uptimeNanoseconds
        let r=Dizfio.infer(source,weights:DizfioParameters.weights,threshold:DizfioParameters.threshold,policy:action)
        let ms=Double(DispatchTime.now().uptimeNanoseconds-t)/1e6
        let json=try JSONSerialization.data(withJSONObject:["text":r.draft,"review":r.review,"changed":r.changed,"ms":ms],options:[.sortedKeys])
        print(String(decoding:json,as:UTF8.self))
    }
}
